//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes (none until compute waterfalling binds a uniform view
    /// per copy), the node's byte in it ([`Lower::bvh_memory`]), the node's
    /// address, whether there is a copy, and the heap slot of the copy's view.
    Memory { handle: Option<V>, byte: V, low: V, high: V, mapped: V, slot: V },
}

/// Result of [`Lower::bvh_memory`]: the heap slot, byte offset, mapped flag,
/// optional view handle (omitted when compute waterfalling binds a uniform
/// handle per copy), and `(page, start)` when top-level directory sharing is
/// active.
struct BvhMem {
    handle: Option<V>,
    byte: V,
    mapped: V,
    slot: V,
    look: Option<(V, V)>,
}
/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        // Validate operands and static descriptors before entering any guard
        // block so early errors never leave a block unterminated.
        let resource_at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let c = self.cur;
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                Some(NodeAt::Buffer { handle, byte })
            }
            BvhNodes::Memory { .. } => None,
        };
        let mem_words = match nodes {
            BvhNodes::Resource => None,
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                Some(words)
            }
        };
        // A walk past its limit ([`Lower::walk_over`]): the test is not
        // made; no child of a box is entered, no triangle hit, so the walk
        // empties its stack and ends with what it found.
        let over = self.walk_over(b);
        let c = self.cur;
        let (k4o, k6o) = (self.s.m.i32(4), self.s.m.i32(6));
        let pair_o = self.s.m.bin(c, Bin::And, pointer, k6o);
        let box_o = self.s.m.cmp(c, pred::EQ, pair_o, k4o);
        let outside: Vec<V> = (0..4)
            .map(|k| {
                let none = self.s.m.i32(bvh::NONE);
                let miss = self.s.m.i32(bvh::MISS[k].to_bits());
                self.s.m.select(c, box_o, none, miss)
            })
            .collect();
        let gate_on = match (guard, over) {
            (g, None) => g,
            (g, Some(over)) => {
                let on = self.s.m.bool(true);
                let go = self.s.m.bin(c, Bin::Xor, over, on);
                Some(match g {
                    Some(g) => self.s.m.bin(c, Bin::And, g, go),
                    None => go,
                })
            }
        };
        let gate = self.begin_guarded(gate_on);
        // Compute the node address and directory lookup inside the guard so
        // inactive lanes and lanes past `walk_limit` skip directory loads and
        // fault branches.
        let mut bvh_look = None;
        let mut at = match (resource_at, mem_words) {
            (Some(buf), None) => buf,
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the node-kind branches:
                // a node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind. Only pixel shaders need a
                // per-lane handle here; compute waterfalling binds a uniform
                // handle per copy below.
                let mem = self.bvh_memory(low, high, true, self.s.pixel);
                bvh_look = mem
                    .look
                    .map(|(page, start)| (low, high, page, mem.slot, start, mem.mapped, mem.handle));
                NodeAt::Memory {
                    slot: mem.slot,
                    handle: mem.handle,
                    byte: mem.byte,
                    low,
                    high,
                    mapped: mem.mapped,
                }
            }
            _ => unreachable!(),
        };
        // Lanes whose nodes are in one copy go together, once per copy, as
        // the console's own waterfalls do: with the copy's view known to be
        // the wave's, the host reads its descriptor once for all the node's
        // loads. Given the view per lane, it read the descriptor again
        // around every load, in a loop of its own each (most of a trace's
        // time on the card); the nodes of a structure are mostly in one copy.
        // (Not in pixel shaders: helper lanes may take no part in wave
        // operations; see [`Lower::memory_waterfall`].)
        // The loop holds the test: each round the lanes still in it whose
        // node is in the first one's copy are tested and leave at the latch.
        // (Leaving to the body from the header caused the host to run the
        // body once after the loop for all lanes with the first lane's view.)
        let waterfall = if let (NodeAt::Memory { slot, low, high, byte, mapped, .. }, false) = (at, self.s.pixel) {
            let (header, body, latch) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
            let c = self.cur;
            self.s.m.terminate(c, Term::Br(header));
            self.s.flags |= flags::WAVE_OPS;
            let i32t = self.s.t.i32;
            let first = self.s.op(header, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[slot]);
            let mine = self.s.m.cmp(header, pred::EQ, slot, first);
            self.s.m.terminate(header, Term::CondBr(mine, body, latch));
            self.cur = body;
            let handle = self.bvh_handle(first, false);
            at = NodeAt::Memory {
                slot: first,
                handle: Some(handle),
                byte,
                low,
                high,
                mapped,
            };
            Some((header, latch, mine))
        } else {
            None
        };
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            results.push((phi, outside[k]));
        }
        if let Some((header, latch, mine)) = waterfall {
            // Out of the loop at its latch, with each lane's results.
            let exit = self.s.m.new_block();
            let end = self.cur;
            self.s.m.terminate(end, Term::Br(latch));
            for r in &mut results {
                let (phi, none) = (self.s.m.phi(latch, i32t), self.s.m.undef(i32t));
                self.s.m.set_phi(phi, vec![(r.0, end), (none, header)]);
                r.0 = phi;
            }
            self.s.m.terminate(latch, Term::CondBr(mine, exit, header));
            self.cur = exit;
        }
        if let Some((_, _, page, slot, start, mapped, _)) = bvh_look {
            let (zero, no) = (self.s.m.i32(0), self.s.m.bool(false));
            results.extend([(page, zero), (slot, zero), (start, zero), (mapped, no)]);
        }
        let out = self.end_guarded(gate, &results);
        if let Some((low, high, _, _, _, _, handle)) = bvh_look {
            // Join completed back at top level of `self.cur_ir`: safe to
            // record for subsequent loads in dominated blocks (`there` is
            // false on the skipped path).
            let view = if gate.is_none() { handle } else { None };
            self.record_look((low, high), out[4], out[5], out[6], out[7], view);
        }
        for (k, &r) in out[..4].iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the heap slot and byte
    /// offset of the host copy holding the address (plus a view handle only
    /// when `need_handle` is set, avoiding an unused nonuniform handle when
    /// compute waterfalling binds a uniform handle per copy). Every caller
    /// runs inside the active guard (`guard = None`).
    fn bvh_memory(&mut self, low: V, high: V, top: bool, need_handle: bool) -> BvhMem {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = need_handle.then(|| self.s.heap_handle(c, slot, false, false, (11, 0)));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return BvhMem {
                handle,
                byte: at,
                mapped: inside,
                slot,
                look: None,
            };
        }
        let page = self.memory_page(low, high);
        let share = top && self.memory_shares();
        let (slot, start, mapped) = if share {
            self.memory_near_lookup(page, (low, high), None)
        } else {
            self.memory_entry(page, None, false)
        };
        self.page_there = Some(mapped);
        let byte = self.memory_byte(start, low);
        let handle = need_handle.then(|| self.bvh_handle(slot, true));
        BvhMem {
            handle,
            byte,
            mapped,
            slot,
            look: share.then_some((page, start)),
        }
    }

    /// The view at heap slot `slot` of title memory ([`Lower::memory_handle_at`]).
    fn bvh_handle(&mut self, slot: V, nonuniform: bool) -> V {
        #[cfg(test)]
        if TEST_MEMORY.get().is_some() {
            return self.s.heap_handle(self.cur, slot, false, false, (11, 0));
        }
        self.memory_handle_at(slot, nonuniform)
    }

    /// The 12 dwords of boxes of the second 64 bytes of a 128-byte node,
    /// and whether their page has a copy. For a node in title memory: in
    /// the same view 64 bytes on, but for a node in the last 64 bytes of its
    /// page, whose second half is in the next page, looked up
    /// ([`Lower::memory`]) and read with a view per lane. Goes on in
    /// another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        let NodeAt::Memory { low, high, byte, mapped, handle, slot } = at else {
            let NodeAt::Buffer { handle, byte } = at else { unreachable!() };
            let size = self.s.m.i32(64);
            let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
            return (self.bvh_node_words(NodeAt::Buffer { handle, byte }, None, 0, 12), None);
        };
        let head = self.cur;
        let (edge, k64) = (self.s.m.i32(0xFFC0), self.s.m.i32(64));
        let bits = self.s.m.bin(head, Bin::And, low, edge);
        let crosses = self.s.m.cmp(head, pred::EQ, bits, edge);
        let (look, same, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(head, Term::CondBr(crosses, look, same));
        self.cur = same;
        let near = self.s.m.bin(same, Bin::Add, byte, k64);
        let here = NodeAt::Memory { low, high, byte: near, mapped, handle, slot };
        let near_words = self.bvh_node_words(here, None, 0, 12);
        let same_end = self.cur;
        self.s.m.terminate(same_end, Term::Br(join));
        self.cur = look;
        let (next_low, next_high) = self.address_plus(low, high, 64);
        let next = self.bvh_memory(next_low, next_high, false, true);
        let next_mapped = next.mapped;
        let next = NodeAt::Memory {
            low: next_low,
            high: next_high,
            byte: next.byte,
            mapped: next_mapped,
            handle: next.handle,
            slot: next.slot,
        };
        let far_words = self.bvh_node_words(next, None, 0, 12);
        let look_end = self.cur;
        self.s.m.terminate(look_end, Term::Br(join));
        self.cur = join;
        let (i32t, i1t) = (self.s.t.i32, self.s.m.type_of(mapped));
        let mut words = Vec::with_capacity(12);
        for (&far, &near) in far_words.iter().zip(&near_words) {
            let p = self.s.m.phi(join, i32t);
            self.s.m.set_phi(p, vec![(far, look_end), (near, same_end)]);
            words.push(p);
        }
        let there = self.s.m.phi(join, i1t);
        self.s.m.set_phi(there, vec![(next_mapped, look_end), (mapped, same_end)]);
        (words, Some(there))
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } => (handle, byte),
            NodeAt::Memory { handle, byte, .. } => (handle.expect("node view handle"), byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let c = self.cur;
            // A node lies on 64 bytes in its copy (a copy holds whole
            // 64 KiB pages from a buffer's start, which is on 64 KiB): four
            // dwords at a multiple of 16 from its start are read as one
            // 16-byte load. The host's translation of raw loads makes one
            // vector load only of an offset it sees is a multiple of 16
            // (`(x << 4) + 16k`); anything else is read dword by dword.
            let (byte, align) = if base.is_none() && n == 4 && node_byte % 16 == 0 {
                let k4 = self.s.m.i32(4);
                let units = self.s.m.bin(c, Bin::LShr, start_byte, k4);
                let byte = self.s.m.bin(c, Bin::Shl, units, k4);
                let byte = if node_byte == 0 {
                    byte
                } else {
                    let k = self.s.m.i32(node_byte);
                    self.s.m.bin(c, Bin::Add, byte, k)
                };
                (byte, self.s.m.i32(16))
            } else {
                let mut byte = start_byte;
                if let Some(b) = base {
                    byte = self.s.m.bin(c, Bin::Add, byte, b);
                }
                let k = self.s.m.i32(node_byte);
                (self.s.m.bin(c, Bin::Add, byte, k), align)
            };
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let mut words = self.bvh_node_words(at, None, 16, 12);
        let (more, second_there) = self.bvh_second_half(at);
        words.extend(more);
        let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
        // (The look for the second half goes on in another block.)
        let wide_block = self.cur;
        self.s.m.terminate(wide_block, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let words = self.bvh_node_words(at, None, 16, 12);
        let f32t = self.s.t.f32;
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = words[n / 2];
            if n % 2 == 1 {
                h = self.s.m.bin(half_block, Bin::LShr, h, k16);
            }
            // The conversion reads the low 16 bits.
            halves.push(self.s.op(
                half_block,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[h],
            ));
        }
        self.s.m.terminate(half_block, Term::Br(join));
        self.cur = join;
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let there = match (at, second_there) {
            (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                let both = self.s.m.bin(join, Bin::And, first, mapped);
                Some([first, first, both, both])
            }
            _ => None,
        };
        let mut coords = Vec::with_capacity(24);
        for n in 0..24 {
            let phi = self.s.m.phi(join, f32t);
            self.s
                .m
                .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
            coords.push(phi);
        }
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = join;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            let from = self.binary(35, enter, fzero);
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The whole node in four 16-byte loads ([`Self::bvh_node_words`]):
        // five vertices of three floats, then the ids in dword 15. The
        // vertices a triangle names are picked from them, not read again.
        let node = self.bvh_node_words(at, None, 0, 16);
        let c = self.cur;
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = node[15];
        let (k2, k3, k15) = (k(self, 2), k(self, 3), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            // Vertex 0 unless another of the five: the maps name 0-4 only.
            let picks: Vec<V> = (1..5u32)
                .map(|v| {
                    let kv = self.s.m.i32(v);
                    self.s.m.cmp(c, pred::EQ, vertex, kv)
                })
                .collect();
            let words: Vec<V> = (0..3usize)
                .map(|a| {
                    let mut w = node[a];
                    for (v, &is) in picks.iter().enumerate() {
                        w = self.s.m.select(c, is, node[3 * (v + 1) + a], w);
                    }
                    w
                })
                .collect();
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}
