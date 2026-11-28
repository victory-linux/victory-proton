//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`victory_shader::emit::SLOT_MEMORY`: the
//! console's ray-tracing structure builder and the programs that walk its
//! structures; the structures themselves lie in plain title memory, in no
//! buffer object).
//!
//! A 64 KiB page in a title buffer that holds all of it is in that buffer's
//! copy ([`crate::shadow`]), which every other access uses. A page outside
//! buffers has a page of its own in an **arena**: memory of ours with a copy
//! on the card ([`crate::shadow::by_address`]). The streamed structures lie
//! anywhere between other data (6.6 GB of title memory in 4 MiB windows, run
//! light-1; 8 GB in windows of 256 KiB, light-2), so a page is what is kept.
//!
//! This module keeps what a shader needs to find the pages:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one for all lists, entries only ever go from empty to filled.
//!   The CPU writes it in memory of its own and shaders read a copy of that
//!   on the card, brought up to date as title memory is (over the bus, every
//!   step of every ray waited for it);
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the pages are there from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. For the structure builder that is the same as a dropped
//! stage, so before one of its dispatches the host makes ready what it can
//! see the dispatch name:
//!
//! - 256 KiB from each root view outside buffers, and where title memory has a
//!   packed ("dehydrated") structure there, all of it: the title ships its
//!   structures packed, and the builder's rehydration stages unpack each in
//!   place once it is streamed in;
//! - 4 MiB from each unordered access view outside buffers (structures built);
//! - the page of each pair of root constants that is a title address and of
//!   each root constant that is one in 256-byte units;
//! - the first page of every structure a list's upload memory names
//!   (a top-level build's instances).
//!
//! **What comes back to title memory**: what the builder stores in title
//! buffers of at most [`BACK`] bytes it names (the sizes the title reads to
//! make a structure smaller). Structures and scratch memory stay on the card
//! (the first whole run of the builder wrote garbage over the title's
//! objects). So an arena's page is the only place a structure is whole, and
//! title memory must not go over it: of a page the title wrote only the
//! dwords that changed since they were last taken go up. A packed structure
//! goes up whole when the builder comes to it, whatever is known of it: the
//! same bytes streamed in again do not differ from those last taken, and the
//! card holds them unpacked (run light-3: a quarter of the structures
//! unpacked a second time, into garbage all over their neighbours).
//!
//! **Stores are bounded**: a structure the builder misreads makes it store
//! anywhere. Pages of title buffers take its stores only once one of its
//! dispatches was given that buffer as an unordered access view (its scratch
//! memory, its results); what else a store reaches is an arena's.
//!
//! A packed structure is gone when title memory has no header of it any more
//! (looked at over [`SWEEP`] frames); the pages it alone has are given back.
//!
//! shortcut: a page held for anything else is kept for the rest of the run.
//! shortcut: pages a list does not name are looked at again in turn, over
//! [`SWEEP`] frames.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use victory_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer).
const COPIES: u32 = (1 << 12) - 1;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// An arena's bytes (256 MiB = 4,096 pages; directory entry dword 1 holds a
/// full 32-bit byte offset up to 4 GiB).
const ARENA: u64 = 256 << 20;
/// What is compared at a time.
const PIECE: usize = 4096;
/// Pages held, at most (3 GiB).
const MOST: usize = 3 << 14;
/// Soft cap on arena pages held (1.5 GiB; configurable via `VICTORY_MEMORY_SOFT_PAGES`).
const SOFT_PAGES: usize = 24_576;
/// Minimum frames since last use before soft-cap LRU may evict a non-packed page.
const EVICT_YOUNG: u64 = 16;

fn parse_soft_pages(val: Option<&str>) -> usize {
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(SOFT_PAGES, |n| n.min(MOST))
}

fn soft_pages() -> usize {
    static CAP: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        parse_soft_pages(std::env::var("VICTORY_MEMORY_SOFT_PAGES").ok().as_deref())
    });
    *CAP
}
/// Pages of title memory with small title buffers in them, at most.
const WINDOWS: usize = 512;
/// The biggest packed structure taken for one.
const PACKED: u64 = 64 << 20;
/// For so many frames what a page holds may still be on its way.
const YOUNG: u64 = 4;
/// Free pages there are, at least, when a list is recorded.
const SPARE: usize = 1024;
/// A packed structure not named for so many frames is another one.
const AGAIN: u64 = 8;
/// From a root view; from one that is written (a structure being built).
const VIEW: u64 = 256 << 10;
const BUILT: u64 = 4 << 20;

/// What is readied from a view the builder writes (a structure being
/// built): [`BUILT`], or `VICTORY_BUILT_MB`.
fn built() -> u64 {
    static SET: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
        std::env::var("VICTORY_BUILT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(BUILT, |mb| mb << 20)
    });
    *SET
}
/// The biggest title buffer whose builder results come back.
const BACK: u64 = 256 << 10;
/// Pages taken from the faults in one frame, at most.
const FAULTS: usize = 128;
/// Arena pages held from the faults, at most, in MiB (recycled FIFO once full;
/// `fxceless/victory-fork 3e573d25`, GPL-3.0). Replaces the unrecycled run cap
/// so rays never permanently lock out pages or exhaust `MOST` on long runs.
const FAULT_MB: usize = 512;
const FAULT_PAGES: usize = (FAULT_MB << 20) / PAGE as usize;
/// A page from a fault is not given back for so many frames after it came.
const FAULT_YOUNG: u64 = 128;
/// A page given back and wanted again within so many frames was still read.
const FAULT_SOON: u64 = 4;

/// `VICTORY_BVH_GEOMETRY=0`: the index and vertex buffers the leaf
/// unpacking stage reads are not made ready (as before `f7ace5b`).
fn geometry_ready() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_BVH_GEOMETRY").is_none_or(|v| v != "0"));
    *ON
}

/// The geometry records at `table` in title memory, while they look like
/// D3D12 triangle records (48 bytes: transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride): each
/// record's index buffer and bytes (0 without one) and vertex buffer and bytes.
fn geometry_records(table: u64) -> Vec<(u64, u64, u64, u64)> {
    const RECORD: usize = 48;
    const MOST_RECORDS: usize = 1024;
    const BIGGEST: u64 = 64 << 20;
    let title = |a: u64| (1 << 32..1 << 40).contains(&a);
    let mut out = Vec::new();
    let mut bytes = [0u8; RECORD];
    for i in 0..MOST_RECORDS {
        crate::host::copy_mapped(bytes.as_mut_ptr(), (table as usize + i * RECORD) as *const u8, RECORD, false);
        let d = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let q = |at: usize| u64::from(d(at)) | u64::from(d(at + 4)) << 32;
        let (index_format, _vertex_format, indices, vertices) = (d(8), d(12), u64::from(d(16)), u64::from(d(20)));
        let (ib, vb, stride) = (q(24), q(32), q(40));
        let index_size = match (index_format, ib) {
            (_, 0) => 0,
            (42, _) => 4,
            _ => 2,
        };
        if !title(vb)
            || !(4..=256).contains(&stride)
            || vertices == 0
            || vertices >= 1 << 24
            || indices >= 1 << 26
            || (index_size > 0 && (!title(ib) || indices == 0))
        {
            break;
        }
        let ib_len = (indices * index_size).min(BIGGEST);
        let vb_len = (vertices * stride).min(BIGGEST);
        out.push((if index_size > 0 { ib } else { 0 }, if index_size > 0 { ib_len } else { 0 }, vb, vb_len));
    }
    out
}

/// The slots the builder was asked structures' compacted sizes into (8-byte
/// aligned addresses), for [`is_size_slot`].
static SIZE_SLOTS: std::sync::RwLock<Option<std::collections::HashSet<u64>>> = std::sync::RwLock::new(None);

fn note_size_slot(slot: u64) {
    let mut set = SIZE_SLOTS.write().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() > 1 << 16 {
        set.clear();
    }
    set.insert(slot & !7);
}

/// Whether `[at, at + len)` holds a slot the builder was asked a structure's
/// compacted size into: copies out of these slots must wait until the list has
/// run so read-back gets the new answer rather than the slot's previous size.
pub(crate) fn is_size_slot(at: u64, len: u64) -> bool {
    if len == 0 || len > 4096 || !slot_copies_late() {
        return false;
    }
    let set = SIZE_SLOTS.read().unwrap_or_else(|e| e.into_inner());
    let Some(set) = set.as_ref() else { return false };
    (at & !7..at + len).step_by(8).any(|a| set.contains(&a))
}

/// `VICTORY_SLOT_COPY_LATE=0`: copies out of size slots are made at
/// submission, as before `ae1624b`.
fn slot_copies_late() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("VICTORY_SLOT_COPY_LATE").is_none_or(|v| v != "0"));
    *ON
}
/// Frames over which every page is looked at once.
const SWEEP: usize = 128;

/// What a draw or dispatch does with title memory by address.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Use {
    Reads,
    /// Stores by address, as the structure builder; `back`: its results in
    /// small title buffers come back.
    Builds { back: bool },
}

/// A page of title memory in an arena.
struct Held {
    /// Where in the arena's memory, and the arena's place in `copies`.
    at: usize,
    copy: usize,
    /// The write-watch asking after which it was last taken (0: never).
    taken: u64,
    /// The frame it was last looked at in, last actively used in, and born in.
    looked: u64,
    used: u64,
    born: u64,
    /// Which of all holdings this is (a page given back may come again).
    serial: u64,
    /// Taken from a fault and named by no list since: 1 if walking/read-only,
    /// 2 if builder or store (0: not from a fault / adopted by a list).
    fault: u8,
    /// Packed structures that have bytes in it, and whether it is held for
    /// them alone.
    owners: u32,
    theirs: bool,
}

/// A packed structure the builder came to.
struct Packed {
    /// The frame it last did.
    frame: u64,
    len: u64,
    /// Its first two dwords in title memory.
    header: u64,
}

struct Memory {
    /// The CPU's entries (number, offset), and the copy shaders read.
    directory: (*mut u32, Arc<Shadow>),
    faults: (ID3D12Resource, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`.
    copies: Vec<Arc<Shadow>>,
    /// Places of title buffers' copies among `copies`.
    numbers: HashMap<usize, usize>,
    /// Arenas: place in `copies`, address.
    arenas: Vec<(usize, usize)>,
    /// By title page.
    pages: HashMap<u64, Held>,
    /// Their numbers and serials in the order they came, and where the sweep is.
    order: Vec<(u64, u64)>,
    sweep: usize,
    /// Windows of title memory itself ([`Memory::map`]).
    windows: usize,
    /// Packed structures the builder came to: the frame it last did.
    packed: HashMap<u64, Packed>,
    /// Their addresses in the order they came, and where the sweep is.
    packed_order: Vec<u64>,
    packed_sweep: usize,
    /// Places of pages that are free: the copy, the address in the arena.
    free: Vec<(usize, usize)>,
    /// Copies of title buffers the builder may store in.
    open: std::collections::HashSet<usize>,
    /// Pages taken from faults, in all.
    faulted: usize,
    /// Holdings so far ([`Held::serial`]).
    holdings: u64,
    /// Arena pages held from faults (read-only walkers, builder/stores) with
    /// their serials in arrival order; how many of each are still held.
    fault_order: [VecDeque<(u64, u64)>; 2],
    fault_held: [usize; 2],
    /// Pages given back for others: the frame, and whether a shader wanted
    /// the page again within [`FAULT_SOON`] frames.
    given: HashMap<u64, (u64, bool)>,
    /// A bit per page above 4 GiB a shader found empty, in all and since the
    /// last report; how many are set.
    wanted: [Vec<u64>; 2],
    wanted_pages: [u64; 2],
    /// Whether the card has room for another arena, asked once a frame.
    room: Option<bool>,
    /// No room was found for a fault page this frame; last ask turned down for room.
    full: bool,
    turned: bool,
    /// Structures whose compacted size the builder was asked for: where the
    /// size goes ([`Memory::size_of_copy`]).
    size_slots: HashMap<u64, u64>,
    /// Per host view heap (by address): the first slot of its run, and how
    /// many copies have their view there.
    heaps: HashMap<usize, (u32, u32)>,
    /// The frame the faults were last read in.
    frame: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    stats: Stats,
    #[cfg(feature = "diagnostics")]
    dump: dump::Dump,
    #[cfg(feature = "diagnostics")]
    trace: trace::Trace,
}

/// Since the last report.
#[derive(Default)]
struct Stats {
    from: Option<(std::time::Instant, u64)>,
    uses: [u64; 2],
    faults: u64,
    unknown: u64,
    back: u64,
    /// Pages looked at, bytes that changed, packed structures sent.
    looked: u64,
    changed: u64,
    packed: u64,
    packed_bytes: u64,
    gone: u64,
    /// Pages that came for an address in constants, a written view, another
    /// view, a structure named in upload memory.
    came: [u64; 4],
    micros: u64,
    /// Geometry records whose index and vertex buffers were made ready for
    /// the leaf unpacking stage.
    geometry: u64,
    /// Fault pages made; left over frame limit / without room / not the title's;
    /// below 4 GiB; left by the builder or stores.
    made: u64,
    left: [u64; 3],
    low: u64,
    builders: u64,
    /// Fault pages given back, wanted again soon, gone with title memory,
    /// soft-cap LRU evicted, adopted.
    given: u64,
    again: u64,
    dead: u64,
    evicted: u64,
    adopted: u64,
    /// Faults by what found them: loads, loads of programs that trace rays,
    /// stores, stores of such programs.
    kinds: [u64; 4],
    /// Faults on pages a window outside buffers holds already.
    in_window: u64,
    /// Copies of structures over 4 MiB readied whole.
    copies_sized: u64,
}

// SAFETY: the mappings are of memory the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let bytes = u64::from(MEMORY_PAGES) * 8;
        // Zeroed, and watched for writes as the title's memory is.
        let entries = crate::upload::reserve(bytes as usize)?;
        let directory = crate::shadow::by_address(entries as u64, bytes)?;
        crate::host::name(&directory.buffer, || "title memory by address: directory".into());
        // Twice the notes a shader knows of: walking programs leave theirs in
        // the first half, the builder in the second ([`ready`]).
        let (faults, data) = host.shared_buffer(u64::from(MEMORY_FAULTS) * 8)?;
        crate::host::name(&faults, || "title memory by address: faults".into());
        // SAFETY: a fresh mapping of at least that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, MEMORY_FAULTS as usize * 8) };
        // SAFETY: a live buffer.
        let gpu = unsafe { faults.GetGPUVirtualAddress() };
        tracing::info!("title memory by address: a shader reads or writes through raw addresses");
        Some(Memory {
            directory: (entries as *mut u32, directory),
            faults: (faults, data.cast::<u32>(), gpu),
            copies: Vec::new(),
            numbers: HashMap::new(),
            arenas: Vec::new(),
            pages: HashMap::new(),
            order: Vec::new(),
            sweep: 0,
            windows: 0,
            packed: HashMap::new(),
            packed_order: Vec::new(),
            packed_sweep: 0,
            free: Vec::new(),
            open: Default::default(),
            faulted: 0,
            holdings: 0,
            fault_order: Default::default(),
            fault_held: [0; 2],
            given: HashMap::new(),
            wanted: [vec![0; MEMORY_PAGES as usize / 64], vec![0; MEMORY_PAGES as usize / 64]],
            wanted_pages: [0; 2],
            room: None,
            full: false,
            turned: false,
            size_slots: HashMap::new(),
            heaps: HashMap::new(),
            frame: u64::MAX,
            refused: Default::default(),
            stats: Stats::default(),
            #[cfg(feature = "diagnostics")]
            dump: Default::default(),
            #[cfg(feature = "diagnostics")]
            trace: Default::default(),
        })
    }

    /// The directory's entry of `page`.
    fn entry(&self, page: u64) -> *mut u32 {
        debug_assert!(page < u64::from(MEMORY_PAGES));
        // SAFETY: inside the directory.
        unsafe { self.directory.0.add(page as usize * 2) }
    }

    /// The place in `copies` of the copy that holds `page`, if one does.
    fn copy_of(&self, page: u64) -> Option<usize> {
        if page >= u64::from(MEMORY_PAGES) {
            return None;
        }
        // SAFETY: an entry of the directory.
        ((unsafe { self.entry(page).read() } & !MEMORY_READ_ONLY) as usize).checked_sub(1)
    }

    /// Whether `page` can be given a place: in the directory, not turned down
    /// this frame, and the title's GPU memory. (A shader's pointer, or a
    /// constant taken for an address, may be anything.)
    fn possible(&mut self, page: u64) -> bool {
        // Not the last entry: addresses past the directory read it, and it
        // stays empty.
        if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
            return false;
        }
        let at = (page * PAGE) as usize;
        let ours = crate::texture::committed(at as *const u8, PAGE as usize)
            && crate::watch::writes(at, at + PAGE as usize, true).is_some();
        if !ours {
            self.refused.insert(page);
            self.stats.unknown += 1;
        }
        ours
    }

    /// Gives a copy a number, if one is left.
    fn number(&mut self, shadow: Arc<Shadow>) -> Option<usize> {
        let key = Arc::as_ptr(&shadow) as usize;
        if let Some(&n) = self.numbers.get(&key) {
            return Some(n);
        }
        if self.copies.len() >= COPIES as usize {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(COPIES, "title memory by address: no number left for another copy; its pages read zeros"));
            return None;
        }
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return None;
        }
        self.copies.push(shadow);
        let n = self.copies.len() - 1;
        self.numbers.insert(key, n);
        Some(n)
    }

    /// Gives `page` a place for a list that names it, if it has none and the
    /// memory is the title's; whether it has one then.
    fn map(&mut self, page: u64) -> bool {
        self.map_for(page, None)
    }

    /// [`Memory::map`]; `fault`: for a page a shader found empty (whether the
    /// builder/store did), taking an arena page only within [`Self::fault_room`].
    fn map_for(&mut self, page: u64, fault: Option<bool>) -> bool {
        if self.copy_of(page).is_some() {
            if let Some(held) = self.pages.get_mut(&page) {
                held.used = self.frame;
            }
            if fault.is_none() {
                self.adopt(page);
            }
            return true;
        }
        if !self.possible(page) {
            return false;
        }
        let start = page * PAGE;
        if crate::shadow::in_buffer(start, PAGE).is_some() {
            let Some(shadow) = crate::shadow::find(start, PAGE) else {
                return false;
            };
            let fresh = !self.numbers.contains_key(&(Arc::as_ptr(&shadow) as usize));
            let Some(n) = self.number(shadow.clone()) else {
                return false;
            };
            // Every page the copy holds whole, not only the one asked for.
            // shortcut: a page of a title buffer inside this one that has a
            // copy of its own is given this copy too.
            if fresh {
                let (first, len) = shadow.span();
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    let entry = self.entry(at / PAGE);
                    // SAFETY: an entry of the directory.
                    if unsafe { entry.read() } == 0 {
                        close(entry, n, at - first);
                    }
                    at += PAGE;
                }
            }
            // SAFETY: as above.
            if unsafe { self.entry(page).read() } == 0 {
                close(self.entry(page), n, start - shadow.span().0);
            }
            return true;
        }
        // Small title buffers in it: what the builder stores in them comes
        // back, so title memory itself.
        if self.windows < WINDOWS && crate::shadow::small_buffer_in(start, PAGE, BACK) {
            if let Some(shadow) = crate::shadow::by_address(start, PAGE)
                && let Some(n) = self.number(shadow)
            {
                self.windows += 1;
                fill(self.entry(page), n, 0);
                return true;
            }
            return false;
        }
        if fault.is_some() && (self.full || !self.fault_room()) {
            (self.full, self.turned) = (true, true);
            return false;
        }
        let cap = soft_pages();
        if self.pages.len() >= cap && self.free.is_empty() {
            self.evict_soft(cap.saturating_sub(SPARE.min(cap / 4)));
        }
        if self.pages.len() >= MOST && !self.give_back() && self.evict_soft(MOST - 1) == 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(MOST, "title memory by address: no more pages are taken; others read zeros"));
            return false;
        }
        if self.free.is_empty() && !self.another() {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        if let Some(builds) = fault
            && let Some(held) = self.pages.get_mut(&page)
        {
            let kind = usize::from(builds);
            held.fault = kind as u8 + 1;
            self.fault_order[kind].push_back((page, held.serial));
            self.fault_held[kind] += 1;
        }
        true
    }

    /// A list names `page`, or a packed structure is unpacked in it: if it
    /// was held from a fault it is no longer evicted.
    fn adopt(&mut self, page: u64) {
        if self.fault_held == [0, 0] {
            return;
        }
        if let Some(held) = self.pages.get_mut(&page)
            && held.fault != 0
        {
            self.fault_held[usize::from(held.fault) - 1] -= 1;
            held.fault = 0;
            self.stats.adopted += 1;
        }
    }

    /// Whether the card has room for another arena (< 97% of VRAM budget).
    fn card_room(&mut self) -> bool {
        *self.room.get_or_insert_with(|| {
            host().and_then(|h| h.video_memory()).is_none_or(|[budget, used, ..]| used + ARENA < budget / 100 * 97)
        })
    }

    /// Room for one more fault page: under [`FAULT_PAGES`] (with an existing
    /// free slot or VRAM room for a new arena), else recycle the oldest page.
    fn fault_room(&mut self) -> bool {
        (self.fault_held[0] + self.fault_held[1] < FAULT_PAGES && (!self.free.is_empty() || self.card_room()))
            || self.give_back()
    }

    /// Gives back the oldest page held from a fault, unless younger than
    /// [`FAULT_YOUNG`] frames.
    fn give_back(&mut self) -> bool {
        let kind = goes_first(self.fault_held);
        while let Some(&(page, serial)) = self.fault_order[kind].front() {
            let Some(born) = self.pages.get(&page).filter(|h| h.serial == serial && h.fault != 0).map(|h| h.born) else {
                self.fault_order[kind].pop_front();
                continue;
            };
            if self.frame.wrapping_sub(born) < FAULT_YOUNG {
                return false;
            }
            self.fault_order[kind].pop_front();
            self.let_go(page);
            self.given.insert(page, (self.frame, false));
            self.stats.given += 1;
            return true;
        }
        false
    }

    /// `page` is given up: its place is free and shaders find it empty again.
    fn let_go(&mut self, page: u64) {
        let Some(held) = self.pages.remove(&page) else { return };
        if held.fault != 0 {
            self.fault_held[usize::from(held.fault) - 1] -= 1;
        }
        self.free.push((held.copy, held.at));
        let entry = self.entry(page);
        // SAFETY: an entry of the directory, under the mutex.
        unsafe { entry.write_volatile(0) };
        crate::watch::wrote(entry as usize, 8);
    }

    /// Evicts oldest non-packed (`owners == 0`) arena pages unused for at
    /// least [`EVICT_YOUNG`] frames until `self.pages.len() <= target`.
    fn evict_soft(&mut self, target: usize) -> usize {
        let victims = evict_candidates(&self.pages, self.frame, target, EVICT_YOUNG);
        let count = victims.len();
        for page in victims {
            self.let_go(page);
        }
        self.stats.evicted += count as u64;
        count
    }
    /// The age in frames of the oldest page held from a fault.
    fn oldest(&mut self) -> u64 {
        let mut age = 0;
        for kind in 0..2 {
            while let Some(&(page, serial)) = self.fault_order[kind].front() {
                match self.pages.get(&page) {
                    Some(h) if h.serial == serial && h.fault != 0 => {
                        age = age.max(self.frame.wrapping_sub(h.born));
                        break;
                    }
                    _ => {
                        self.fault_order[kind].pop_front();
                    }
                }
            }
        }
        age
    }

    /// Another arena's pages.
    fn another(&mut self) -> bool {
        let Some(at) = crate::upload::reserve(ARENA as usize) else {
            return false;
        };
        let Some(n) = crate::shadow::by_address(at as u64, ARENA).and_then(|s| self.number(s)) else {
            return false;
        };
        self.arenas.push((n, at));
        // The lowest first.
        self.free.extend((0..(ARENA / PAGE) as usize).rev().map(|i| (n, at + i * PAGE as usize)));
        true
    }

    /// `page` is held at `at` in the arena that is `copy`.
    fn hold(&mut self, page: u64, at: usize, copy: usize) {
        self.holdings += 1;
        let serial = self.holdings;
        self.pages.insert(
            page,
            Held { at, copy, taken: 0, looked: u64::MAX, used: self.frame, born: self.frame, serial, fault: 0, owners: 0, theirs: false },
        );
        self.order.push((page, serial));
        fill(self.entry(page), copy, at as u64 - self.copies[copy].span().0);
    }

    /// The packed structure at `address` is gone: the pages it alone had are
    /// given back.
    fn gone(&mut self, address: u64) {
        let Some(packed) = self.packed.remove(&address) else { return };
        for page in address / PAGE..=(address + packed.len - 1) / PAGE {
            let release = match self.pages.get_mut(&page) {
                Some(held) => {
                    held.owners = held.owners.saturating_sub(1);
                    held.owners == 0 && held.theirs
                }
                None => continue,
            };
            if release {
                self.let_go(page);
            }
        }
        self.stats.gone += 1;
    }

    /// Whether the packed structure at `address` is still in title memory.
    fn there(&self, address: u64) -> bool {
        let mut header = [0u8; 8];
        crate::texture::committed(address as *const u8, 8) && {
            crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
            self.packed.get(&address).is_some_and(|p| p.header == u64::from_le_bytes(header))
        }
    }

    /// Looks at some of the pages and packed structures again.
    fn look_again(&mut self) {
        let steps = self.order.len().div_ceil(SWEEP);
        for _ in 0..steps {
            let dir = self.directory.0;
            let (bring, dead, gone) = sweep_order_step(
                &mut self.pages,
                &mut self.order,
                &mut self.sweep,
                &mut self.packed,
                &mut self.free,
                &mut self.fault_held,
                self.frame,
                |page| crate::texture::committed((page * PAGE) as *const u8, PAGE as usize),
                |page| {
                    debug_assert!(page < u64::from(MEMORY_PAGES));
                    // SAFETY: an entry of the directory, under the mutex.
                    let entry = unsafe { dir.add(page as usize * 2) };
                    // SAFETY: as above.
                    unsafe { entry.write_volatile(0) };
                    crate::watch::wrote(entry as usize, 8);
                },
            );
            self.stats.dead += dead;
            self.stats.gone += gone;
            if let Some(page) = bring {
                self.bring(page, page + 1);
            } else if self.order.is_empty() {
                break;
            }
        }
        for _ in 0..self.packed_order.len().div_ceil(SWEEP) {
            self.packed_sweep = (self.packed_sweep + 1) % self.packed_order.len();
            let address = self.packed_order[self.packed_sweep];
            if !self.packed.contains_key(&address) {
                self.packed_order.swap_remove(self.packed_sweep);
                if self.packed_order.is_empty() {
                    break;
                }
            } else if !self.there(address) {
                self.gone(address);
            }
        }
    }

    /// A dispatch of the builder was given `address` to write: if it is in a
    /// title buffer's copy, stores by address reach that from here on.
    fn opens(&mut self, address: u64) {
        let Some(n) = self.map(address / PAGE).then(|| self.copy_of(address / PAGE)).flatten() else {
            return;
        };
        if self.pages.contains_key(&(address / PAGE)) || !self.open.insert(n) {
            return;
        }
        // (Its pages hold what the CPU writes beside the builder's scratch.)
        self.copies[n].keep_stores();
        let (first, len) = self.copies[n].span();
        tracing::info!(
            start = format_args!("{first:#x}"),
            len,
            "title memory by address: the structure builder may store in a title buffer"
        );
        for page in first.div_ceil(PAGE)..(first + len) / PAGE {
            if self.copy_of(page) == Some(n) {
                fill(self.entry(page), n, page * PAGE - first);
            }
        }
    }

    /// [`Memory::map`] of the pages of `[address, address + len)`, up to the
    /// first that is not the title's, and what the title wrote there since
    /// they were taken goes into the arenas.
    fn ready(&mut self, address: u64, len: u64) {
        let first = address / PAGE;
        let mut end = first;
        while end * PAGE < address + len && self.map(end) {
            end += 1;
        }
        self.bring(first, end);
    }

    /// Takes the pages `[first, end)` that are in arenas from title memory
    /// where it wrote them.
    fn bring(&mut self, first: u64, end: u64) {
        // Once a frame: the builder names the same pages list after list.
        let frame = self.frame;
        if !(first..end).any(|page| self.pages.get(&page).is_some_and(|h| h.looked != frame)) {
            return;
        }
        let started = std::time::Instant::now();
        let answer = crate::watch::writes((first * PAGE) as usize, (end * PAGE) as usize, true);
        for page in first..end {
            let Some(held) = self.pages.get_mut(&page) else {
                continue;
            };
            if held.looked == frame {
                continue;
            }
            held.looked = frame;
            self.stats.looked += 1;
            let wrote = answer
                .as_ref()
                .map(|(_, w)| w.binary_search_by_key(&(page as usize), |w| w.0).map_or(0, |i| w[i].1));
            let now = answer.as_ref().map_or(1, |a| a.0);
            let stale = held.taken == 0 || wrote.is_none_or(|w| w > held.taken);
            if !stale {
                continue;
            }
            let never = std::mem::replace(&mut held.taken, now.max(1)) == 0;
            let shadow = &self.copies[held.copy];
            let base = held.at - shadow.span().0 as usize;
            let mut title = [0u8; PIECE];
            for piece in (0..PAGE as usize).step_by(PIECE) {
                let from = (page * PAGE) as usize + piece;
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, PIECE, false);
                // SAFETY: a page of an arena of ours, under the mutex.
                let ours = unsafe { std::slice::from_raw_parts_mut((held.at + piece) as *mut u8, PIECE) };
                self.stats.changed += merge(&title, ours, never) as u64 * 4;
            }
            if never {
                shadow.resend(base, base + PAGE as usize);
            }
        }
        self.stats.micros += started.elapsed().as_micros() as u64;
    }

    /// The bytes of a packed structure title memory has at `address` by now,
    /// and its first two dwords.
    fn packed_at(&self, address: u64) -> Option<(u64, u64)> {
        if address & 0xFF != 0 {
            return None;
        }
        let mut header = [0u8; 8];
        crate::host::copy_mapped(header.as_mut_ptr(), address as *const u8, 8, false);
        let header = u64::from_le_bytes(header);
        Some((packed_len(header)?, header))
    }

    /// At the submission of a list whose builder dispatch was given `address`
    /// outside buffers, in the order of its copies: what title memory has
    /// there now goes up. When the dispatch is recorded it may not be there
    /// yet: the title's queue waits for its streaming. (Nothing is asked of
    /// the write watch here: the submission's asking stands.)
    fn land(&mut self, address: u64) {
        let page = address / PAGE;
        if !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize) {
            return;
        }
        let Some((len, header)) = self.packed_at(address) else {
            // Anything else: what came since its page was first taken.
            for page in page..=(address + VIEW - 1) / PAGE {
                if self.pages.get(&page).is_some_and(|h| h.born + YOUNG >= self.frame) {
                    self.take(page, 0, PAGE as usize, false);
                }
            }
            return;
        };
        if let Some(known) = self.packed.get_mut(&address) {
            let soon = known.frame + AGAIN >= self.frame;
            known.frame = self.frame;
            if known.header == header && soon {
                return;
            }
            if known.header != header {
                self.gone(address);
            }
        }
        let last = (address + len - 1) / PAGE;
        if !self.packed.contains_key(&address) {
            self.packed.insert(address, Packed { frame: self.frame, len, header });
            self.packed_order.push(address);
            for page in page..=last {
                let new = self.copy_of(page).is_none();
                if new && !self.place(page) {
                    continue;
                }
                if let Some(held) = self.pages.get_mut(&page) {
                    held.owners += 1;
                    held.theirs |= new;
                }
                self.adopt(page);
            }
            self.stats.packed_bytes += len;
        }
        for page in page..=last {
            let from = address.max(page * PAGE) - page * PAGE;
            let to = (address + len).min((page + 1) * PAGE) - page * PAGE;
            self.take(page, from as usize, to as usize, true);
        }
        self.stats.packed += 1;
    }

    /// A place in an arena for a page of committed title memory, at a
    /// submission: only one there is already (the list brings up the arenas
    /// it knew when it was recorded).
    fn place(&mut self, page: u64) -> bool {
        if page < 0x1_0000
            || page >= u64::from(MEMORY_PAGES) - 1
            || !crate::texture::committed((page * PAGE) as *const u8, PAGE as usize)
            || crate::shadow::in_buffer(page * PAGE, PAGE).is_some()
        {
            return false;
        }
        let Some((copy, at)) = self.free.pop() else {
            return false;
        };
        self.hold(page, at, copy);
        crate::watch::wrote(self.entry(page) as usize, 8);
        self.take(page, 0, PAGE as usize, true);
        true
    }

    /// Bytes `from..to` of `page` from title memory into its arena's page, at
    /// a submission; `whole`: sent whether they differ from those last taken
    /// or not.
    fn take(&mut self, page: u64, from: usize, to: usize, whole: bool) {
        let Some(held) = self.pages.get_mut(&page) else { return };
        held.used = self.frame;
        let (copy, held_at) = (held.copy, held.at);
        let shadow = &self.copies[copy];
        let base = held_at - shadow.span().0 as usize;
        let mut title = [0u8; PIECE];
        let mut at = from;
        while at < to {
            let n = (PIECE - at % PIECE).min(to - at);
            crate::host::copy_mapped(title.as_mut_ptr(), (page as usize * PAGE as usize + at) as *const u8, n, false);
            // SAFETY: a page of an arena of ours, under the mutex.
            let ours = unsafe { std::slice::from_raw_parts_mut((held_at + at) as *mut u8, n) };
            if *ours != title[..n] {
                ours.copy_from_slice(&title[..n]);
                crate::watch::wrote(held_at + at, n);
            }
            at += n;
        }
        if whole {
            shadow.resend(base + from, base + to);
        }
    }

    /// The pages shaders found empty since the last frame: those that are
    /// the title's get a place, at most [`FAULTS`] a frame, within a recycled
    /// [`FAULT_PAGES`] arena budget.
    fn take_faults(&mut self) {
        let mut raw = Vec::new();
        // (Dword 0 of each half is a sink.)
        for i in (1..2 * MEMORY_FAULTS as usize).filter(|&i| i != MEMORY_FAULTS as usize) {
            // SAFETY: inside the faults' mapping; the GPU may be writing,
            // a number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let noted = unsafe { at.read_volatile() };
            if noted != 0 {
                self.stats.kinds[(noted >> 30) as usize] += 1;
                let page = u64::from(noted & 0x3FFF_FFFF);
                let stored = noted & (1 << 31) != 0;
                if page >= 0x1_0000 && crate::shadow::window_over(page * PAGE, PAGE).is_some() {
                    self.stats.in_window += 1;
                }
                raw.push((page, i > MEMORY_FAULTS as usize || stored));
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if raw.is_empty() {
            return;
        }
        let mut pages = noted(raw);
        let builders = pages.iter().filter(|p| p.1).count();
        let low = pages.partition_point(|p| p.0 < 0x1_0000);
        let frame = self.frame;
        let mut again = 0;
        for &(page, _) in &pages[low..] {
            for i in 0..2 {
                self.wanted_pages[i] += u64::from(mark(&mut self.wanted[i], page));
            }
            if let Some(given) = self.given.get_mut(&page)
                && !given.1
                && frame.wrapping_sub(given.0) <= FAULT_SOON
            {
                given.1 = true;
                again += 1;
            }
        }
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let say = said < 40 || said.is_multiple_of(100);
        let some: Vec<String> = pages[low..]
            .iter()
            .step_by(pages[low..].len().div_ceil(12).max(1))
            .filter(|_| say)
            .map(|&(p, _)| format!("{:#x}", p * PAGE))
            .collect();
        // Those given back and wanted again first: they are actively read.
        if !self.given.is_empty() {
            let given = &self.given;
            pages.sort_by_cached_key(|p| !given.contains_key(&p.0));
        }
        let (mut made, gave) = (0, self.stats.given);
        let mut left = [0u32; 4];
        for &(page, builds) in &pages {
            if self.copy_of(page).is_some() {
                continue;
            }
            if page < 0x1_0000 || page >= u64::from(MEMORY_PAGES) - 1 || self.refused.contains(&page) {
                left[2] += 1;
            } else if made >= FAULTS {
                left[0] += 1;
            } else if self.map_for(page, Some(builds)) {
                made += 1;
                self.faulted += 1;
                self.given.remove(&page);
                self.bring(page, page + 1);
            } else if self.refused.contains(&page) {
                left[2] += 1;
            } else if std::mem::take(&mut self.turned) {
                left[1] += 1;
            } else {
                left[3] += 1;
            }
        }
        let s = &mut self.stats;
        s.faults += pages.len() as u64;
        s.made += made as u64;
        for (sum, n) in s.left.iter_mut().zip(left) {
            *sum += u64::from(n);
        }
        s.low += low as u64;
        s.builders += builders as u64;
        s.again += again;
        if say {
            let (given_back, oldest) = (self.stats.given - gave, self.oldest());
            tracing::warn!(
                frame = self.frame,
                pages = pages.len(),
                made,
                held = self.pages.len(),
                over_the_frame = left[0],
                no_room = left[1],
                not_the_titles = left[2],
                no_place = left[3],
                below_4_gib = low,
                by_the_builder = builders,
                from_faults = self.fault_held[0] + self.fault_held[1],
                given_back,
                wanted_again = again,
                oldest,
                ?some,
                "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); those that are the title's are there now"
            );
        }
    }

    /// The size of a structure the builder copies (compacts) from `from`: what
    /// the title read for it from the slot its size was asked into, if that
    /// is a size over 4 MiB and under 64 MiB. The copy wrote it whole: past
    /// the 4 MiB readied from a written view its stores were dropped and the
    /// structure stood cut off.
    fn size_of_copy(&self, from: u64) -> Option<u64> {
        if from < 1 << 32 || crate::shadow::in_buffer(from, 1).is_some() {
            return None;
        }
        let slot = *self.size_slots.get(&from)?;
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), slot as *const u8, 8, false);
        let len = u64::from_le_bytes(b);
        (BUILT < len && len <= 64 << 20).then_some(len)
    }

    /// The structures named in a list's upload memory around `address`
    /// (instances of a top-level build: a structure's address is their last
    /// 8 bytes): the first page of each.
    fn named_in_upload(&mut self, address: u64) {
        let Some((from, len)) = crate::upload::block(address as usize) else {
            return;
        };
        // SAFETY: the block is handed out and stays mapped; the title wrote
        // it before it recorded the dispatch.
        let words = unsafe { std::slice::from_raw_parts(from as *const u64, len / 8) };
        let mut seen = std::collections::HashSet::new();
        for &word in words {
            if word & 0xFF == 0 && (1 << 32..1 << 37).contains(&word) && seen.insert(word / PAGE) && self.map(word / PAGE) {
                let page = word / PAGE;
                self.bring(page, page + 1);
            }
        }
    }

    /// A small title buffer whose results come back, if its pages are
    /// windows of title memory itself (or a copy of the buffer's own).
    fn small(&mut self, list: &HostList, start: u64, len: u64) {
        let mut at = start;
        while at < start + len {
            let page = at / PAGE;
            let n = ((page + 1) * PAGE).min(start + len) - at;
            self.map(page);
            if let Some(k) = self.copy_of(page)
                && !self.pages.contains_key(&page)
            {
                self.copies[k].refresh(list, at, n);
                self.copies[k].gpu_writes(list, at, n);
                self.stats.back += 1;
            }
            at += n;
        }
    }

    /// Every copy is brought up to date when `list` is submitted, after what
    /// it deferred so far (once until a copy of the title's intervenes).
    fn bring_up(&self, list: &HostList) {
        let (start, len) = self.directory.1.span();
        self.directory.1.refresh(list, start, len);
        for shadow in &self.copies {
            let (start, len) = shadow.span();
            shadow.refresh(list, start, len);
        }
    }

    /// Every ten seconds or so, what was used.
    fn report(&mut self) {
        let now = std::time::Instant::now();
        let (since, frame) = *self.stats.from.get_or_insert((now, self.frame));
        if now.duration_since(since).as_secs_f64() < 10.0 {
            return;
        }
        let frames = self.frame.wrapping_sub(frame).max(1) as f64;
        let oldest = self.oldest();
        let wanted = self.wanted_pages;
        self.wanted[1].fill(0);
        self.wanted_pages[1] = 0;
        let now_frame = self.frame;
        self.given.retain(|_, given| now_frame.wrapping_sub(given.0) < 2 * FAULT_YOUNG);
        if self.order.len() > 2 * self.pages.len() + 4096 {
            let pages = &self.pages;
            self.order.retain(|&(p, serial)| pages.get(&p).is_some_and(|h| h.serial == serial));
            self.sweep = if self.order.is_empty() { 0 } else { self.sweep % self.order.len() };
        }
        for kind in 0..2 {
            if self.fault_order[kind].len() > 2 * self.fault_held[kind] + 4096 {
                let pages = &self.pages;
                self.fault_order[kind].retain(|&(p, serial)| pages.get(&p).is_some_and(|h| h.serial == serial && h.fault != 0));
            }
        }
        let s = std::mem::take(&mut self.stats);
        if s.geometry > 0 {
            tracing::info!(records = s.geometry, "title memory by address: index and vertex buffers made ready for the leaf unpacking stage since the last line");
        }
        tracing::info!(
            "title memory by address: {} pages ({} MB) in {} arenas, {} copies in all; per frame {:.0} dispatches that read, {:.0} that build, \
             {:.1} pages that had no copy, {:.1} pages turned down, {:.1} results brought back; {:.0} pages looked at, {:.1} KB changed, \
             {:.1} packed structures ({} there), {:.2} ms; {} windows; since the last line {} KB of packed structures came and {} of them went, \
             and pages for constants {}, views written {}, others {}, upload memory {}, faults in all {}; \
             from faults {} pages held ({} MB of at most {}: walkers {}, builder/stores {}), oldest {} frames; \
             since the last line {} made, {} given back ({} wanted again within {} frames), {} dead, {} evicted, {} adopted; \
             faults/f: {:.1} loads, {:.1} loads RT, {:.1} stores, {:.1} stores RT, {:.1} in window, {:.1} not title ({:.1} <4G), {:.1} over frame, {:.1} no room, {:.1} builder/store; \
             {} big copies sized; wanted >4G: {} since last, {} in all",
            self.pages.len(),
            (self.pages.len() as u64 * PAGE) >> 20,
            self.arenas.len(),
            self.copies.len(),
            s.uses[0] as f64 / frames,
            s.uses[1] as f64 / frames,
            s.faults as f64 / frames,
            s.unknown as f64 / frames,
            s.back as f64 / frames,
            s.looked as f64 / frames,
            s.changed as f64 / 1024.0 / frames,
            s.packed as f64 / frames,
            self.packed.len(),
            s.micros as f64 / 1000.0 / frames,
            self.windows,
            s.packed_bytes >> 10,
            s.gone,
            s.came[0],
            s.came[1],
            s.came[2],
            s.came[3],
            self.faulted,
            self.fault_held[0] + self.fault_held[1],
            ((self.fault_held[0] + self.fault_held[1]) as u64 * PAGE) >> 20,
            FAULT_MB,
            self.fault_held[0],
            self.fault_held[1],
            oldest,
            s.made,
            s.given,
            s.again,
            FAULT_SOON,
            s.dead,
            s.evicted,
            s.adopted,
            s.kinds[0] as f64 / frames,
            s.kinds[1] as f64 / frames,
            s.kinds[2] as f64 / frames,
            s.kinds[3] as f64 / frames,
            s.in_window as f64 / frames,
            s.left[2] as f64 / frames,
            s.low as f64 / frames,
            s.left[0] as f64 / frames,
            s.left[1] as f64 / frames,
            s.builders as f64 / frames,
            s.copies_sized,
            wanted[1],
            wanted[0]
        );
        self.stats.from = Some((now, self.frame));
    }
}

/// A list with this key ([`HostList::used`]) asks the builder for sizes.
const SIZES: usize = usize::MAX - (9 << 33);

/// Whether a submission that asks for the sizes of structures is waited for,
/// and landed, before the title goes on (`VICTORY_BVH_SIZES_WAIT=1`; off).
///
/// Off: it does not help. In run light-15, with it, 33 of 154 copies had the
/// slot's old size still (all of them recorded one frame after the size was
/// asked for) against 53 of 230 in light-11, 48 of 275 dynamic structures
/// were good, and the title asks in every frame, so every frame waits (109 ms
/// against 90). The title reads the slot before our submission of the asking
/// list is through, or reads it for another purpose; not known.
///
/// The title asks for a new structure's compacted size (a program of one
/// thread stores it into a small buffer), reads it a frame or two later
/// without looking whether it is there, takes memory of that size and copies
/// the structure into it. With submissions that land up to two frames late it
/// read what the slot held before, some other structure's size, and the copy
/// wrote over its neighbours: of 230 such copies of run light-11, 99 were
/// asked for two frames earlier and landed in that frame, none of those with
/// the right size.
fn sizes_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_SIZES_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a dispatch of the builder is its program of a structure's size:
/// one thread, the structure's address and what to store (1: the compacted
/// size) as constants, a small title buffer to store into.
fn asks_size(written: &[u64], constants: &[u32], threads: Option<[u32; 3]>) -> bool {
    threads == Some([1, 1, 1])
        && matches!(*constants, [_, hi, 1..=3, ..] if (1..0x20).contains(&hi))
        && written.first().is_some_and(|&at| crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK))
}

/// Whether one of `lists` asks for sizes.
pub(crate) fn asked_sizes<'a>(lists: impl Iterator<Item = &'a HostList>) -> bool {
    let mut lists = lists;
    let asked = sizes_wait() && lists.any(|l| l.used(SIZES));
    if asked {
        static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() || n.is_multiple_of(100) {
            tracing::info!(n, frame = crate::frame::current(), "submissions that ask for structures' sizes, waited for");
        }
    }
    asked
}


/// The notes of a frame (the page, whether the builder or a store left it) in
/// page order, a page both left once, keeping the builder/store flag.
fn noted(mut raw: Vec<(u64, bool)>) -> Vec<(u64, bool)> {
    raw.sort_unstable();
    raw.dedup_by(|later, first| {
        let same = first.0 == later.0;
        first.1 |= same && later.1;
        same
    });
    raw
}

/// Whose fault page is given back first: read-only walker pages first;
/// builder/store pages only once they are more than half of [`FAULT_PAGES`]
/// or all there are.
fn goes_first(held: [usize; 2]) -> usize {
    usize::from(held[0] == 0 || held[1] > FAULT_PAGES / 2)
}

/// Selects oldest non-packed (`owners == 0`) arena pages unused for at least
/// `min_age` frames to bring `pages.len()` down to `target`.
fn evict_candidates(pages: &HashMap<u64, Held>, frame: u64, target: usize, min_age: u64) -> Vec<u64> {
    let Some(need) = pages.len().checked_sub(target).filter(|&n| n > 0) else {
        return Vec::new();
    };
    let mut candidates: Vec<(u64, u64, u64)> = pages
        .iter()
        .filter(|(_, h)| h.owners == 0 && frame.wrapping_sub(h.used) >= min_age)
        .map(|(&page, h)| (h.used, h.serial, page))
        .collect();
    if candidates.len() > need {
        candidates.select_nth_unstable(need);
        candidates.truncate(need);
    }
    candidates.into_iter().map(|(_, _, page)| page).collect()
}

/// One step of [`Memory::look_again`]'s page sweep: reclaims any uncommitted
/// title page (fault, view, geometry, sized copy, or packed) while keeping
/// `owners`, `fault_held`, `free`, and directory entries consistent.
#[allow(clippy::too_many_arguments)]
fn sweep_order_step(
    pages: &mut HashMap<u64, Held>,
    order: &mut Vec<(u64, u64)>,
    sweep: &mut usize,
    packed: &mut HashMap<u64, Packed>,
    free: &mut Vec<(usize, usize)>,
    fault_held: &mut [usize; 2],
    frame: u64,
    mut committed: impl FnMut(u64) -> bool,
    mut clear_entry: impl FnMut(u64),
) -> (Option<u64>, u64, u64) {
    if order.is_empty() {
        return (None, 0, 0);
    }
    *sweep = (*sweep + 1) % order.len();
    let (page, serial) = order[*sweep];
    let owners = pages.get(&page).filter(|h| h.serial == serial).map(|h| h.owners);
    let dead = owners.is_some()
        && (frame / SWEEP as u64 + page).is_multiple_of(4)
        && !committed(page);
    let (mut dead_count, mut gone_count) = (0u64, 0u64);
    if dead {
        if owners.is_some_and(|o| o > 0) {
            let stale: Vec<u64> = packed
                .iter()
                .filter(|&(&a, p)| a / PAGE <= page && page <= (a + p.len - 1) / PAGE)
                .map(|(&a, _)| a)
                .collect();
            for a in stale {
                if let Some(p) = packed.remove(&a) {
                    for pg in a / PAGE..=(a + p.len - 1) / PAGE {
                        let release = match pages.get_mut(&pg) {
                            Some(h) => {
                                h.owners = h.owners.saturating_sub(1);
                                h.owners == 0 && h.theirs
                            }
                            None => continue,
                        };
                        if release && let Some(h) = pages.remove(&pg) {
                            if h.fault != 0 {
                                fault_held[usize::from(h.fault) - 1] -= 1;
                            }
                            free.push((h.copy, h.at));
                            clear_entry(pg);
                        }
                    }
                    gone_count += 1;
                }
            }
        }
        if pages.get(&page).is_some_and(|h| h.serial == serial && h.owners == 0)
            && let Some(h) = pages.remove(&page)
        {
            if h.fault != 0 {
                fault_held[usize::from(h.fault) - 1] -= 1;
            }
            free.push((h.copy, h.at));
            clear_entry(page);
            dead_count += 1;
        }
    }
    let live = !dead && pages.get(&page).is_some_and(|h| h.serial == serial);
    if live {
        (Some(page), dead_count, gone_count)
    } else {
        order.swap_remove(*sweep);
        (None, dead_count, gone_count)
    }
}

/// Sets `page`'s bit; whether it was not set.
fn mark(bits: &mut [u64], page: u64) -> bool {
    let Some(word) = bits.get_mut((page / 64) as usize) else {
        return false;
    };
    let bit = 1 << (page % 64);
    let new = *word & bit == 0;
    *word |= bit;
    new
}

/// [`fill`] of a page stores by address do not reach.
fn close(entry: *mut u32, n: usize, offset: u64) {
    fill(entry, n | MEMORY_READ_ONLY as usize, offset);
}

/// The offset first: a shader that sees the number sees it too.
fn fill(entry: *mut u32, n: usize, offset: u64) {
    // The ray-tracing node test reads a node's 16-byte quarters as such
    // (`victory_shader::emit` `bvh_node_words`): a page on less than 16
    // bytes in its copy would read the wrong bytes there.
    if offset % 16 != 0 {
        static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::warn!(offset, "a page of title memory lies on less than 16 bytes in its copy");
        }
    }
    // SAFETY: an entry of the directory, under the mutex.
    unsafe {
        entry.add(1).write_volatile(offset as u32);
        entry.write_volatile(n as u32 + 1);
    }
}

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= PACKED).then_some(len)
}

/// Puts what `title` holds into `ours` (what was last taken): the dwords that
/// differ. How many.
fn merge(title: &[u8; PIECE], ours: &mut [u8], never: bool) -> usize {
    if never {
        ours.copy_from_slice(title);
        return PIECE / 4;
    }
    if ours == title {
        return 0;
    }
    let mut changed = 0;
    for (t, o) in title.chunks_exact(4).zip(ours.chunks_exact_mut(4)) {
        if t != o {
            o.copy_from_slice(t);
            changed += 1;
        }
    }
    changed
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name is made ready (`addresses`: its root views, of them
/// `written` those it writes; `constants`: its root constants, see the
/// module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted. None if the host cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    written: &[u64],
    constants: &[u32],
    use_: Use,
    threads: Option<[u32; 3]>,
) -> Option<Ready> {
    let mut guard = MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        (m.room, m.full) = (None, false);
        m.take_faults();
        m.look_again();
        m.evict_soft(soft_pages());
        m.report();
        #[cfg(feature = "diagnostics")]
        m.trace.look(frame);
    }
    #[cfg(feature = "diagnostics")]
    if use_ != Use::Reads {
        m.trace.dispatch(frame, list, addresses, written, constants, threads);
    }
    let builds = use_ != Use::Reads;
    if builds && sizes_wait() && asks_size(written, constants, threads) {
        list.first_use(SIZES);
    }
    if builds
        && asks_size(written, constants, threads)
        && let [lo, hi, 1, ..] = *constants
        && let Some(&slot) = written.first()
    {
        if m.size_slots.len() > 1 << 16 {
            m.size_slots.clear();
        }
        m.size_slots.insert(u64::from(lo) | u64::from(hi) << 32, slot);
        note_size_slot(slot);
    }
    if builds
        && threads == Some([32, 1, 1])
        && let [from, to] = *written
        && let Some(len) = m.size_of_copy(from)
        && list.first_use(usize::MAX - (7 << 33) - (to >> 2 & 0x7FFF_FFFF) as usize)
    {
        m.ready(from, len);
        m.ready(to, len);
        m.stats.copies_sized += 1;
    }
    // The builder's stage that unpacks a streamed structure's leaves (groups
    // of 1,024 threads): reads each triangle's indices and vertices through
    // 48-byte geometry records. Ready those vertex/index buffers before the
    // stage runs so unpacked leaves are not baked as zeros (`f7ace5b`).
    if builds
        && threads == Some([1024, 1, 1])
        && geometry_ready()
        && let [0, 0, 0, _, _, _, _, 1, ..] = *constants
    {
        for &table in addresses {
            if table < 1 << 32 || table >= 1 << 40 || table & 7 != 0 || !list.first_use(usize::MAX - (3 << 26) - (table / PAGE) as usize) {
                continue;
            }
            for (ib, ib_len, vb, vb_len) in geometry_records(table) {
                if ib_len > 0 {
                    m.ready(ib, ib_len);
                }
                m.ready(vb, vb_len);
                m.stats.geometry += 1;
            }
        }
    }
    if builds && m.free.len() < SPARE {
        let cap = soft_pages();
        if m.pages.len() + m.free.len() >= cap {
            m.evict_soft(cap.saturating_sub(SPARE));
        }
        while m.free.len() < SPARE && m.pages.len() + m.free.len() < MOST && m.another() {}
    }
    m.stats.uses[usize::from(builds)] += 1;
    // Once per list and page named: the builder dispatches hundreds of times
    // a frame with the same arguments.
    const READ: usize = usize::MAX - 0x6d;
    let named = |kind: usize, at: u64| list.first_use(usize::MAX - (kind << 26) - (at / PAGE) as usize);
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units (the builder's alone). A constant that only
    // looks like one names memory nothing reads; one that is not the title's
    // memory is refused.
    let held = |m: &Memory| m.pages.len() as u64;
    let before = held(m);
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0x1F).contains(&high)
            && c >= 0x1_0000
        {
            let at = u64::from(c) | u64::from(high) << 32;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
        if builds && (0x0100_0000..0x2000_0000).contains(&c) {
            let at = u64::from(c) << 8;
            if named(1, at) {
                m.ready(at, 1);
            }
        }
    }
    let mut came = [held(m) - before, 0, 0, 0];
    for &at in addresses.iter().filter(|&&a| a >= 1 << 32) {
        // (Several structures to a page.)
        let mut packed = false;
        if builds
            && list.first_use(usize::MAX - (3 << 33) - (at >> 8) as usize)
            && crate::shadow::in_buffer(at, 1).is_none()
            && m.possible(at / PAGE)
        {
            // What it needs, as far as it is known now; the rest when the
            // list is submitted ([`Memory::land`]).
            if let Some((len, _)) = m.packed_at(at) {
                packed = true;
                for page in at / PAGE..=(at + len - 1) / PAGE {
                    let new = m.copy_of(page).is_none();
                    if m.map(page)
                        && new
                        && let Some(held) = m.pages.get_mut(&page)
                    {
                        held.theirs = true;
                    }
                }
                m.bring(at / PAGE, (at + len - 1) / PAGE + 1);
            }
            list.defer_host(move || {
                if let Some(m) = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    m.land(at);
                }
            });
            m.bring_up(list);
        }
        if builds && written.contains(&at) && list.first_use(usize::MAX - (4 << 33) - (at >> 2 & 0x7FFF_FFFF) as usize) {
            if let Some((start, len)) = crate::shadow::in_buffer(at, 1)
                && len <= BACK
                && use_ == (Use::Builds { back: true })
                && list.first_use(usize::MAX - (5 << 33) - (start >> 2 & 0x7FFF_FFFF) as usize)
            {
                m.small(list, start, len);
            }
            m.opens(at);
            if !packed && crate::shadow::in_buffer(at, 1).is_none() {
                #[cfg(feature = "diagnostics")]
                {
                    let built = m.dump.built.entry(at).or_insert((frame, frame, 0));
                    (built.1, built.2) = (frame, built.2 + 1);
                }
                let before = held(m);
                m.ready(at, built());
                came[1] += held(m).saturating_sub(before);
            }
        }
        if packed || !named(2, at) {
            continue;
        }
        let before = held(m);
        match crate::shadow::in_buffer(at, 1) {
            Some(_) => {
                m.ready(at, 1);
                m.named_in_upload(at);
                came[3] += held(m).saturating_sub(before);
            }
            None => {
                m.ready(at, if builds { VIEW } else { PAGE });
                came[2] += held(m).saturating_sub(before);
            }
        }
    }
    for (sum, n) in m.stats.came.iter_mut().zip(came) {
        *sum += n;
    }
    let key = std::ptr::from_ref(heap) as usize;
    let (base, made) = match m.heaps.get(&key) {
        Some(&run) => run,
        None => {
            // Held for the heap's life: not given back with a list's slots.
            let base = heap.dynamic(COPIES + 1)?;
            // Every slot of the run: a number shows no view of another kind.
            for n in 0..=COPIES {
                heap.null_raw_uav_at(base + n);
            }
            (base, 0)
        }
    };
    for (n, shadow) in m.copies.iter().enumerate().skip(made as usize) {
        let (_, len) = shadow.span();
        heap.raw_uav_at(base + 1 + n as u32, &shadow.buffer, 0, len);
    }
    m.heaps.insert(key, (base, m.copies.len() as u32));
    // Every copy by every list that has come to by-address memory, whoever
    // numbered it: an arena another list made while this one was being
    // recorded was brought up to date by that list's submission alone, which
    // may run after this one's (structures unpacked from zeros, and then
    // written over by the arena's first upload: in frames that stream much in
    // half of them, run light-8).
    let first_read = list.first_use(READ);
    if list.first_use(usize::MAX - (6 << 33) - m.copies.len()) {
        m.bring_up(list);
    }
    if first_read {
        list.keep(&m.faults.0);
        #[cfg(feature = "diagnostics")]
        m.dump(list, addresses);
    }
    #[cfg(feature = "diagnostics")]
    if use_ == Use::Reads {
        m.dump.walked(addresses);
    }
    let directory = &m.directory.1;
    Some(Ready {
        directory: directory.gpu(directory.span().0),
        faults: m.faults.2 + if builds { u64::from(MEMORY_FAULTS) * 4 } else { 0 },
        base,
    })
}

/// `VICTORY_BVH_TRACE=1`: the sizes the builder is asked for (its program of
/// one thread that stores a structure's compacted size) and when title memory
/// has them, and the copies to a place of that size.
#[cfg(feature = "diagnostics")]
mod trace {
    use super::*;

    #[derive(Default)]
    pub(super) struct Trace {
        /// Frame, where the size goes, the structure, what title memory had.
        asked: Vec<(u64, u64, u64, u64)>,
        /// By structure, what its size was when last seen to change.
        sizes: HashMap<u64, (u64, u64)>,
        said: u32,
    }

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_TRACE").is_some_and(|v| v == "1"))
    }

    fn value(at: u64) -> u64 {
        let mut b = [0u8; 8];
        crate::host::copy_mapped(b.as_mut_ptr(), at as *const u8, 8, false);
        u64::from_le_bytes(b)
    }

    impl Trace {
        fn say(&mut self, text: String) {
            self.said += 1;
            if self.said < 6000 {
                tracing::info!("bvh trace: {text}");
            }
        }

        pub(super) fn look(&mut self, frame: u64) {
            if !on() {
                return;
            }
            let mut gone = Vec::new();
            for i in 0..self.asked.len() {
                let (then, at, structure, was) = self.asked[i];
                let now = value(at);
                if now != was {
                    self.sizes.insert(structure, (now, frame));
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: {was:#x} -> {now:#x}"));
                } else if frame > then + 60 {
                    gone.push(i);
                    self.say(format!("frame {frame}: size of {structure:#x} at {at:#x} asked in {then}: still {was:#x}"));
                }
            }
            for i in gone.into_iter().rev() {
                self.asked.swap_remove(i);
            }
        }

        pub(super) fn dispatch(
            &mut self,
            frame: u64,
            list: &HostList,
            addresses: &[u64],
            written: &[u64],
            constants: &[u32],
            threads: Option<[u32; 3]>,
        ) {
            if !on() {
                return;
            }
            let _ = addresses;
            let list = std::ptr::from_ref(list) as usize & 0xFFFF_FFFF;
            if threads == Some([1, 1, 1])
                && let [lo, hi, mode, ..] = *constants
                && (1..=3).contains(&mode)
                && hi < 0x20
                && let Some(&at) = written.first()
                && crate::shadow::in_buffer(at, 1).is_some_and(|b| b.1 <= BACK)
            {
                let structure = u64::from(lo) | u64::from(hi) << 32;
                let was = value(at);
                self.say(format!("frame {frame} list {list:x}: asks mode {mode} of {structure:#x} to {at:#x}, there {was:#x}"));
                if mode == 1 {
                    self.asked.push((frame, at, structure, was));
                }
            } else if threads == Some([32, 1, 1])
                && let [from, to] = *written
                && [from, to].iter().all(|&a| a >= 1 << 32 && crate::shadow::in_buffer(a, 1).is_none())
            {
                let known = self.sizes.get(&from).copied();
                self.say(format!("frame {frame} list {list:x}: copies {from:#x} to {to:#x} constants {:x?}, its size was {known:x?}", &constants[..constants.len().min(4)]));
            }
        }
    }
}

/// `VICTORY_MEMORY_DUMP=<folder>`: when a file `go` appears there, the arenas
/// as the card holds them are copied out and written (`arena-<n>.bin`), with
/// `pages.txt` (title page, arena, offset) and the structures the walking
/// programs were given: to look at the structures offline.
#[cfg(feature = "diagnostics")]
mod dump {
    use super::*;

    #[derive(Default)]
    pub(super) struct Dump {
        walked: std::collections::BTreeSet<u64>,
        /// Views the builder was given to write outside buffers: the first
        /// and the last frame, how often.
        pub(super) built: std::collections::BTreeMap<u64, (u64, u64, u64)>,
        /// The frame it is written at, and the copies.
        due: Option<(u64, Vec<(ID3D12Resource, usize)>)>,
        done: bool,
    }

    impl Dump {
        pub(super) fn walked(&mut self, addresses: &[u64]) {
            if !self.done && self.walked.len() < 64 {
                self.walked.extend(addresses);
            }
        }
    }

    fn folder() -> Option<&'static std::path::PathBuf> {
        static FOLDER: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
        FOLDER.get_or_init(|| std::env::var_os("VICTORY_MEMORY_DUMP").map(Into::into)).as_ref()
    }

    fn turn(buffer: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: the same pointer, not counted; the barrier is
                    // used while the buffer lives.
                    pResource: unsafe { std::mem::transmute_copy(buffer) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    impl Memory {
        /// At a list's first use: the copies are recorded into it.
        pub(super) fn dump(&mut self, list: &HostList, _: &[u64]) {
            let Some(folder) = folder() else { return };
            if let Some((due, _)) = &self.dump.due {
                if self.frame < *due {
                    return;
                }
                let copies = self.dump.due.take().map(|d| d.1).unwrap_or_default();
                let mut text = String::new();
                for a in &self.dump.walked {
                    text += &format!("walked {a:#x}\n");
                }
                for (a, (first, last, n)) in &self.dump.built {
                    text += &format!("built {a:#x} {first} {last} {n}\n");
                }
                for (a, p) in &self.packed {
                    text += &format!("packed {a:#x} {} {}\n", p.len, p.frame);
                }
                text += &format!("frame {}\n", self.frame);
                for (page, held) in &self.pages {
                    let arena = self.arenas.iter().position(|a| a.0 == held.copy).unwrap_or(usize::MAX);
                    let at = held.at - self.arenas[arena].1;
                    text += &format!("{:#x} {arena} {at:#x}\n", page * PAGE);
                }
                let _ = std::fs::write(folder.join("pages.txt"), text);
                for (n, (_, data)) in copies.iter().enumerate() {
                    // SAFETY: a mapping of an arena's bytes; the copies ran
                    // frames ago.
                    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, ARENA as usize) };
                    let _ = std::fs::write(folder.join(format!("arena-{n}.bin")), bytes);
                }
                tracing::info!(arenas = copies.len(), "title memory by address: the arenas are written out");
                return;
            }
            if self.dump.done || !folder.join("go").exists() {
                return;
            }
            self.dump.done = true;
            let Some(host) = host() else { return };
            let mut copies = Vec::new();
            for &(n, _) in &self.arenas {
                let buffer = &self.copies[n].buffer;
                let Some((to, data)) = host.shared_buffer(ARENA) else { break };
                // SAFETY: an open list; live buffers of those sizes. The list
                // has not used the arena yet.
                unsafe {
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.list.CopyBufferRegion(&to, 0, buffer, 0, ARENA);
                    list.list.ResourceBarrier(&[turn(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                }
                list.keep(&to);
                copies.push((to, data as usize));
            }
            self.dump.due = Some((self.frame + 12, copies));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_takes_what_changed() {
        let mut title = [7u8; PIECE];
        let mut ours = vec![0u8; PIECE];
        assert_eq!(merge(&title, &mut ours, true), PIECE / 4);
        assert_eq!(ours, title);
        assert_eq!(merge(&title, &mut ours, false), 0);
        // A dword of it.
        title[41] = 8;
        assert_eq!(merge(&title, &mut ours, false), 1);
        assert_eq!(ours, title);
    }

    #[test]
    fn a_packed_structure_is_known_by_its_header() {
        let header = |version: u32, nodes: u32| u64::from(version) | u64::from(nodes) << 32;
        assert_eq!(packed_len(header(0x8102_0006, 0x9a1a)), Some(0x9a1b * 64));
        // Unpacked, a top level, another version, no size, too big.
        assert_eq!(packed_len(header(0x8002_0006, 0x9a1a)), None);
        assert_eq!(packed_len(header(0x0000_0006, 5)), None);
        assert_eq!(packed_len(header(0x8102_0007, 5)), None);
        assert_eq!(packed_len(header(0x8102_0006, 0)), None);
        assert_eq!(packed_len(header(0x8102_0006, 1 << 21)), None);
    }

    #[test]
    fn a_frames_notes_come_once_a_page_and_the_builders_stay_the_builders() {
        let notes = noted(vec![(0x2_0000, false), (0x10, true), (0x1_0005, true), (0x1_0005, false), (0x1_0004, false)]);
        assert_eq!(notes, [(0x10, true), (0x1_0004, false), (0x1_0005, true), (0x2_0000, false)]);
        assert_eq!(notes.partition_point(|p| p.0 < 0x1_0000), 1);
    }

    #[test]
    fn the_walking_programs_pages_from_faults_go_first() {
        assert_eq!(FAULT_PAGES, 8192);
        assert_eq!(goes_first([100, 100]), 0);
        assert_eq!(goes_first([1, FAULT_PAGES / 2]), 0);
        assert_eq!(goes_first([100, FAULT_PAGES / 2 + 1]), 1);
        assert_eq!(goes_first([0, 3]), 1);
    }

    #[test]
    fn a_page_wanted_is_counted_once() {
        let mut bits = vec![0u64; 4];
        assert!(mark(&mut bits, 65));
        assert!(!mark(&mut bits, 65));
        assert!(mark(&mut bits, 64));
        assert_eq!(bits, [0, 3, 0, 0]);
        assert!(!mark(&mut bits, 4 * 64));
    }

    #[test]
    fn size_slots_mark_their_8_byte_range_as_late_copies() {
        let slot = 0x7000_1234_0040;
        assert!(!is_size_slot(slot, 8));
        note_size_slot(slot);
        assert!(is_size_slot(slot, 8));
        assert!(is_size_slot(slot - 8, 16));
        assert!(!is_size_slot(slot + 8, 8));
        assert!(!is_size_slot(slot, 0));
    }

    fn test_held(at: usize, serial: u64, used: u64, fault: u8, owners: u32, theirs: bool) -> Held {
        Held { at, copy: 0, taken: 0, looked: u64::MAX, used, born: used, serial, fault, owners, theirs }
    }

    #[test]
    fn uncommitted_non_fault_and_packed_pages_are_reclaimed() {
        let mut pages = HashMap::new();
        let mut order = Vec::new();
        let mut packed = HashMap::new();
        let mut free = Vec::new();
        let mut fault_held = [1, 0];
        let mut cleared = Vec::new();

        // Page 4: non-fault view page (uncommitted -> must be reclaimed).
        // Page 8: fault walker page (uncommitted -> reclaimed + fault_held decremented).
        // Page 12: packed-owned `theirs` page (uncommitted -> packed gone + reclaimed).
        // Page 16: packed-owned non-`theirs` page (uncommitted -> packed gone + reclaimed).
        // Page 20: committed non-fault page (stays live and is brought).
        pages.insert(4, test_held(0x1000, 1, 10, 0, 0, false));
        pages.insert(8, test_held(0x2000, 2, 10, 1, 0, false));
        pages.insert(12, test_held(0x3000, 3, 10, 0, 1, true));
        pages.insert(16, test_held(0x4000, 4, 10, 0, 1, false));
        pages.insert(20, test_held(0x5000, 5, 10, 0, 0, false));
        for &(p, s) in &[(4, 1), (8, 2), (12, 3), (16, 4), (20, 5)] {
            order.push((p, s));
        }
        packed.insert(12 * PAGE, Packed { frame: 10, len: PAGE, header: 1 });
        packed.insert(16 * PAGE, Packed { frame: 10, len: PAGE, header: 2 });

        // All test page numbers are multiples of 4, so at frame 0 `(0 + page) % 4 == 0`.
        let mut sweep = order.len() - 1;
        let mut brought = Vec::new();
        let mut dead_total = 0;
        let mut gone_total = 0;
        for _ in 0..8 {
            let (bring, dead, gone) = sweep_order_step(
                &mut pages,
                &mut order,
                &mut sweep,
                &mut packed,
                &mut free,
                &mut fault_held,
                0,
                |p| p == 20,
                |p| cleared.push(p),
            );
            if let Some(p) = bring {
                brought.push(p);
            }
            dead_total += dead;
            gone_total += gone;
        }

        assert_eq!(pages.keys().copied().collect::<Vec<_>>(), vec![20]);
        assert!(packed.is_empty());
        assert_eq!(fault_held, [0, 0]);
        assert_eq!(free.len(), 4);
        cleared.sort_unstable();
        assert_eq!(cleared, vec![4, 8, 12, 16]);
        assert_eq!(dead_total, 3);
        assert_eq!(gone_total, 2);
        assert!(brought.contains(&20));
    }

    #[test]
    fn soft_cap_evicts_oldest_non_packed_pages_and_keeps_packed_and_young() {
        let mut pages = HashMap::new();
        let frame = 100;
        // Oldest non-packed pages (eligible, ordered by used then serial).
        pages.insert(1, test_held(0x1000, 1, 10, 0, 0, false));
        pages.insert(2, test_held(0x2000, 2, 20, 0, 0, false));
        pages.insert(3, test_held(0x3000, 3, 50, 0, 0, false));
        // Packed page (owners > 0): never evicted even though very old.
        pages.insert(4, test_held(0x4000, 4, 1, 0, 1, true));
        // Young non-packed page (age < EVICT_YOUNG): never evicted.
        pages.insert(5, test_held(0x5000, 5, frame - EVICT_YOUNG + 1, 0, 0, false));

        // Under cap: nothing evicted.
        assert!(evict_candidates(&pages, frame, 5, EVICT_YOUNG).is_empty());

        // Cap at 3 -> need 2 victims -> picks the two oldest eligible pages (1 and 2).
        let mut victims = evict_candidates(&pages, frame, 3, EVICT_YOUNG);
        victims.sort_unstable();
        assert_eq!(victims, vec![1, 2]);

        // Cap at 1 -> only 3 eligible pages exist (1, 2, 3); packed (4) and young (5) are preserved.
        let mut all_eligible = evict_candidates(&pages, frame, 1, EVICT_YOUNG);
        all_eligible.sort_unstable();
        assert_eq!(all_eligible, vec![1, 2, 3]);

        assert_eq!(parse_soft_pages(None), SOFT_PAGES);
        assert_eq!(parse_soft_pages(Some("16384")), 16384);
        assert_eq!(parse_soft_pages(Some("999999")), MOST);
        assert_eq!(ARENA, 256 << 20);
    }
}
