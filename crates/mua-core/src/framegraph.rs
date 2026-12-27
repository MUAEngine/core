// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The frame graph.
//!
//! A frame is **declared**, then **compiled**, then **executed**. Passes say
//! what they read and write; the graph works out the rest.
//!
//! # Why not just call things in order
//!
//! Because the ordering, the memory and the synchronization are all derivable
//! from the declarations, and deriving them is what stops them from being
//! wrong. Hand-written barriers at every call site are where most Vulkan bugs
//! come from, and hand-managed transient memory is where the rest come from.
//!
//! Compilation does four things:
//!
//! 1. **Orders** passes so every producer runs before its consumers.
//! 2. **Culls** passes whose outputs nobody reads, transitively. A debug
//!    overlay that is switched off costs nothing, without an `if` anywhere.
//! 3. **Computes resource lifetimes** — first write to last read.
//! 4. **Aliases transient memory** between resources whose lifetimes do not
//!    overlap, so a 4K depth buffer and a 4K bloom target can share one
//!    allocation.
//!
//! # Example
//!
//! ```
//! use mua_core::{FrameGraph, ResourceDesc};
//!
//! let mut fg = FrameGraph::new();
//! let depth  = fg.create("depth",  ResourceDesc::texture(1920, 1080, 4));
//! let color  = fg.create("color",  ResourceDesc::texture(1920, 1080, 4));
//! let unused = fg.create("unused", ResourceDesc::texture(256, 256, 4));
//!
//! fg.add_pass("depth-prepass").writes(depth).build();
//! fg.add_pass("forward").reads(depth).writes(color).build();
//! fg.add_pass("dead-end").writes(unused).build();   // nobody reads `unused`
//!
//! let compiled = fg.compile(&[color]).expect("no cycles");
//!
//! assert_eq!(compiled.order().len(), 2, "the dead-end pass was culled");
//! assert_eq!(compiled.culled().len(), 1);
//! ```

use std::collections::HashMap;

/// A handle to a resource inside a [`FrameGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(u32);

impl ResourceId {
    /// Index into the graph's resource list.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// A handle to a pass inside a [`FrameGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PassId(u32);

impl PassId {
    /// Index into the graph's pass list.
    #[inline]
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// How a pass touches a resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read only.
    Read,
    /// Write only; previous contents are not needed.
    Write,
    /// Read and write; previous contents are needed.
    ///
    /// Several passes may `ReadWrite` one resource; they chain in declaration
    /// order after the single `Write` that produced it. That is how a
    /// read-modify-write sequence gets a defined result without the graph
    /// having to guess an order.
    ReadWrite,
}

impl Access {
    /// `true` when the pass reads existing contents.
    #[inline]
    #[must_use]
    pub const fn reads(self) -> bool {
        matches!(self, Self::Read | Self::ReadWrite)
    }

    /// `true` when the pass produces new contents.
    #[inline]
    #[must_use]
    pub const fn writes(self) -> bool {
        matches!(self, Self::Write | Self::ReadWrite)
    }
}

/// What a transient resource needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    /// Width in texels, or bytes for a buffer.
    pub width: u32,
    /// Height in texels; 1 for a buffer.
    pub height: u32,
    /// Bytes per texel.
    pub bytes_per_texel: u32,
}

impl ResourceDesc {
    /// A 2D texture.
    #[must_use]
    pub const fn texture(width: u32, height: u32, bytes_per_texel: u32) -> Self {
        Self { width, height, bytes_per_texel }
    }

    /// A linear buffer of `bytes`.
    #[must_use]
    pub const fn buffer(bytes: u32) -> Self {
        Self { width: bytes, height: 1, bytes_per_texel: 1 }
    }

    /// Total size in bytes.
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        self.width as u64 * self.height as u64 * self.bytes_per_texel as u64
    }
}

#[derive(Clone, Debug)]
struct ResourceNode {
    name: String,
    desc: ResourceDesc,
    /// Imported resources are owned outside the graph and are never aliased or
    /// culled — the graph does not know what else holds them.
    imported: bool,
}

#[derive(Clone, Debug)]
struct PassNode {
    name: String,
    accesses: Vec<(ResourceId, Access)>,
    /// A pass with side effects beyond its declared writes — a readback, a
    /// query, a present. Never culled, because the graph cannot see why it
    /// matters.
    side_effects: bool,
}

/// Why compilation failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphError {
    /// The declared dependencies form a cycle.
    Cycle {
        /// Names of the passes involved, in declaration order.
        passes: Vec<String>,
    },
    /// A pass read a resource nothing ever writes.
    ReadBeforeWrite {
        /// The pass.
        pass: String,
        /// The resource.
        resource: String,
    },
    /// Two passes write the same resource, so the result would depend on
    /// ordering the graph is free to choose.
    AmbiguousWriter {
        /// The resource.
        resource: String,
        /// The passes that write it.
        passes: Vec<String>,
    },
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cycle { passes } => write!(
                f,
                "the frame graph has a cycle through: {}. \
                 A pass cannot read a resource that depends on its own output.",
                passes.join(" -> ")
            ),
            Self::ReadBeforeWrite { pass, resource } => write!(
                f,
                "pass '{pass}' reads '{resource}', which no pass writes. \
                 Either add a producing pass or import the resource."
            ),
            Self::AmbiguousWriter { resource, passes } => write!(
                f,
                "'{resource}' is written by more than one pass ({}). \
                 Use ReadWrite on the second pass to make the ordering explicit.",
                passes.join(", ")
            ),
        }
    }
}

impl std::error::Error for GraphError {}

/// Builds one pass's declarations.
///
/// Returned by [`FrameGraph::add_pass`]. Call [`PassBuilder::build`] to add it;
/// dropping without building adds nothing, so a conditionally-constructed pass
/// can simply not be built.
pub struct PassBuilder<'a> {
    graph: &'a mut FrameGraph,
    name: String,
    accesses: Vec<(ResourceId, Access)>,
    side_effects: bool,
}

impl PassBuilder<'_> {
    /// Declares a read.
    #[must_use]
    pub fn reads(mut self, resource: ResourceId) -> Self {
        self.accesses.push((resource, Access::Read));
        self
    }

    /// Declares a write.
    #[must_use]
    pub fn writes(mut self, resource: ResourceId) -> Self {
        self.accesses.push((resource, Access::Write));
        self
    }

    /// Declares a read-modify-write.
    #[must_use]
    pub fn read_writes(mut self, resource: ResourceId) -> Self {
        self.accesses.push((resource, Access::ReadWrite));
        self
    }

    /// Marks the pass as having effects the graph cannot see, so it is never
    /// culled.
    #[must_use]
    pub fn with_side_effects(mut self) -> Self {
        self.side_effects = true;
        self
    }

    /// Adds the pass to the graph.
    pub fn build(self) -> PassId {
        #[allow(clippy::cast_possible_truncation)]
        let id = PassId(self.graph.passes.len() as u32);
        self.graph.passes.push(PassNode {
            name: self.name,
            accesses: self.accesses,
            side_effects: self.side_effects,
        });
        id
    }
}

/// A frame, before compilation.
#[derive(Debug, Default)]
pub struct FrameGraph {
    passes: Vec<PassNode>,
    resources: Vec<ResourceNode>,
}

impl FrameGraph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a transient resource, owned and possibly aliased by the graph.
    pub fn create(&mut self, name: impl Into<String>, desc: ResourceDesc) -> ResourceId {
        #[allow(clippy::cast_possible_truncation)]
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceNode { name: name.into(), desc, imported: false });
        id
    }

    /// Declares a resource that lives outside the graph — a swapchain image, a
    /// persistent buffer.
    ///
    /// Never aliased and never culled, because the graph cannot know what else
    /// holds it.
    pub fn import(&mut self, name: impl Into<String>, desc: ResourceDesc) -> ResourceId {
        #[allow(clippy::cast_possible_truncation)]
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceNode { name: name.into(), desc, imported: true });
        id
    }

    /// Begins declaring a pass.
    pub fn add_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        PassBuilder { graph: self, name: name.into(), accesses: Vec::new(), side_effects: false }
    }

    /// Number of declared passes.
    #[must_use]
    pub fn pass_count(&self) -> usize {
        self.passes.len()
    }

    /// Number of declared resources.
    #[must_use]
    pub fn resource_count(&self) -> usize {
        self.resources.len()
    }

    /// Compiles the graph, producing an execution order.
    ///
    /// `outputs` are the resources the frame must actually produce. Anything
    /// not reachable from them, and not marked with side effects, is culled.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] when the declarations are contradictory: a cycle,
    /// a read of something nothing writes, or two writers of one resource.
    ///
    /// # Panics
    ///
    /// Panics if internal bookkeeping is inconsistent, which would be a bug in
    /// this module rather than in the caller's declarations.
    pub fn compile(self, outputs: &[ResourceId]) -> Result<CompiledGraph, GraphError> {
        // --- who writes what -------------------------------------------
        //
        // A resource may have at most one plain `Write` — its producer — plus
        // any number of `ReadWrite` passes, which chain after it in
        // declaration order. Two plain writers would make the result depend on
        // an ordering the graph is free to choose, which is silent
        // nondeterminism and far better caught here.
        let mut writers: HashMap<ResourceId, Vec<PassId>> = HashMap::new();
        let mut producer: HashMap<ResourceId, PassId> = HashMap::new();

        for (i, pass) in self.passes.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let pid = PassId(i as u32);
            for &(res, access) in &pass.accesses {
                if !access.writes() {
                    continue;
                }
                if access == Access::Write {
                    if let Some(existing) = producer.get(&res) {
                        return Err(GraphError::AmbiguousWriter {
                            resource: self.resources[res.index() as usize].name.clone(),
                            passes: vec![
                                self.passes[existing.index() as usize].name.clone(),
                                pass.name.clone(),
                            ],
                        });
                    }
                    producer.insert(res, pid);
                    // The producer goes first in the chain whatever order it
                    // was declared in: a pass that creates a resource's
                    // contents must run before one that modifies them, and a
                    // caller is free to declare the consumer first.
                    writers.entry(res).or_default().insert(0, pid);
                } else {
                    writers.entry(res).or_default().push(pid);
                }
            }
        }

        // The last writer in declaration order is what a reader depends on.
        let writer: HashMap<ResourceId, PassId> =
            writers.iter().map(|(&r, w)| (r, *w.last().expect("non-empty"))).collect();

        // --- every read must have a producer ---------------------------
        for pass in &self.passes {
            for &(res, access) in &pass.accesses {
                let node = &self.resources[res.index() as usize];
                if access == Access::Read && !node.imported && !writers.contains_key(&res) {
                    return Err(GraphError::ReadBeforeWrite {
                        pass: pass.name.clone(),
                        resource: node.name.clone(),
                    });
                }
            }
        }

        // --- cull backwards from the requested outputs -----------------
        let mut needed = vec![false; self.passes.len()];
        let mut stack: Vec<PassId> = Vec::new();

        for out in outputs {
            if let Some(&p) = writer.get(out) {
                stack.push(p);
            }
        }
        for (i, pass) in self.passes.iter().enumerate() {
            if pass.side_effects {
                #[allow(clippy::cast_possible_truncation)]
                stack.push(PassId(i as u32));
            }
        }

        while let Some(p) = stack.pop() {
            let idx = p.index() as usize;
            if needed[idx] {
                continue;
            }
            needed[idx] = true;
            for &(res, access) in &self.passes[idx].accesses {
                if !access.reads() {
                    continue;
                }
                // Depend on the writer immediately before this pass in the
                // resource's chain, not merely the last one overall.
                if let Some(chain) = writers.get(&res) {
                    match chain.iter().position(|&w| w == p) {
                        Some(0) => {}
                        Some(pos) => stack.push(chain[pos - 1]),
                        None => {
                            if let Some(&last) = chain.last() {
                                if last != p {
                                    stack.push(last);
                                }
                            }
                        }
                    }
                }
            }
        }

        // --- order the survivors ---------------------------------------
        let order = Self::topological_order(&self.passes, &writer, &writers, &needed)?;

        let culled: Vec<PassId> = (0..self.passes.len())
            .filter(|&i| !needed[i])
            .map(|i| {
                #[allow(clippy::cast_possible_truncation)]
                PassId(i as u32)
            })
            .collect();

        // --- lifetimes and aliasing ------------------------------------
        let lifetimes = Self::compute_lifetimes(&self.passes, &order);
        let (assignments, peak) = Self::assign_memory(&self.resources, &lifetimes, &order);

        Ok(CompiledGraph {
            pass_names: self.passes.iter().map(|p| p.name.clone()).collect(),
            resource_names: self.resources.iter().map(|r| r.name.clone()).collect(),
            order,
            culled,
            lifetimes,
            assignments,
            peak_bytes: peak,
        })
    }

    /// Kahn's algorithm over the surviving passes.
    #[allow(clippy::too_many_lines)]
    fn topological_order(
        passes: &[PassNode],
        writer: &HashMap<ResourceId, PassId>,
        writers: &HashMap<ResourceId, Vec<PassId>>,
        needed: &[bool],
    ) -> Result<Vec<PassId>, GraphError> {
        let n = passes.len();
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indegree = vec![0_usize; n];

        for (i, pass) in passes.iter().enumerate() {
            if !needed[i] {
                continue;
            }
            for &(res, access) in &pass.accesses {
                if !access.reads() {
                    continue;
                }
                // A pass inside the resource's writer chain is already ordered
                // by the chain edges below. Pointing it at the LAST writer
                // instead would make it depend on a pass that runs after it,
                // which the cycle check correctly reports as a cycle.
                let depends_on = match writers.get(&res) {
                    Some(chain) => match chain.iter().position(|&w| w.index() as usize == i) {
                        Some(0) => continue,
                        Some(pos) => chain[pos - 1],
                        None => match writer.get(&res) {
                            Some(&w) => w,
                            None => continue,
                        },
                    },
                    None => continue,
                };
                let p = depends_on.index() as usize;
                if p == i || !needed[p] {
                    continue;
                }
                edges[p].push(i);
                indegree[i] += 1;
            }
        }

        // Successive writers of one resource chain in declaration order, so a
        // read-modify-write sequence has a defined result.
        for chain in writers.values() {
            for pair in chain.windows(2) {
                let (a, b) = (pair[0].index() as usize, pair[1].index() as usize);
                if a == b || !needed[a] || !needed[b] {
                    continue;
                }
                edges[a].push(b);
                indegree[b] += 1;
            }
        }

        // Declaration order among ready passes, so compilation is deterministic
        // — the same graph must always produce the same schedule, or a frame
        // becomes unreproducible.
        let mut ready: Vec<usize> = (0..n).filter(|&i| needed[i] && indegree[i] == 0).collect();
        ready.sort_unstable();

        let mut order = Vec::new();
        while let Some(i) = ready.first().copied() {
            ready.remove(0);
            #[allow(clippy::cast_possible_truncation)]
            order.push(PassId(i as u32));
            for &next in &edges[i] {
                indegree[next] -= 1;
                if indegree[next] == 0 {
                    ready.push(next);
                    ready.sort_unstable();
                }
            }
        }

        let expected = needed.iter().filter(|&&b| b).count();
        if order.len() != expected {
            let involved: Vec<String> = (0..n)
                .filter(|&i| needed[i] && !order.iter().any(|p| p.index() as usize == i))
                .map(|i| passes[i].name.clone())
                .collect();
            return Err(GraphError::Cycle { passes: involved });
        }
        Ok(order)
    }

    /// First and last position in `order` at which each resource is touched.
    fn compute_lifetimes(
        passes: &[PassNode],
        order: &[PassId],
    ) -> HashMap<ResourceId, (usize, usize)> {
        let mut lifetimes: HashMap<ResourceId, (usize, usize)> = HashMap::new();
        for (step, pass) in order.iter().enumerate() {
            for &(res, _) in &passes[pass.index() as usize].accesses {
                lifetimes.entry(res).and_modify(|(_, last)| *last = step).or_insert((step, step));
            }
        }
        lifetimes
    }

    /// Packs transient resources into reusable memory slots.
    ///
    /// Greedy first-fit over slots whose previous occupant has expired. Not
    /// optimal — optimal packing is NP-hard — but it captures the case that
    /// matters: large targets used in disjoint parts of the frame share one
    /// allocation instead of each holding its own.
    fn assign_memory(
        resources: &[ResourceNode],
        lifetimes: &HashMap<ResourceId, (usize, usize)>,
        order: &[PassId],
    ) -> (HashMap<ResourceId, u32>, u64) {
        let _ = order;
        // Slot -> (last step in use, size in bytes).
        let mut slots: Vec<(usize, u64)> = Vec::new();
        let mut assignments = HashMap::new();

        // Largest first, so a big resource claims a slot before a small one
        // settles into it.
        let mut live: Vec<(ResourceId, (usize, usize))> = lifetimes
            .iter()
            .filter(|(r, _)| !resources[r.index() as usize].imported)
            .map(|(&r, &l)| (r, l))
            .collect();
        live.sort_by(|a, b| {
            let sa = resources[a.0.index() as usize].desc.byte_size();
            let sb = resources[b.0.index() as usize].desc.byte_size();
            sb.cmp(&sa).then(a.1 .0.cmp(&b.1 .0)).then(a.0.cmp(&b.0))
        });

        for (res, (first, last)) in live {
            let size = resources[res.index() as usize].desc.byte_size();
            let found = slots.iter().position(|&(slot_last, slot_size)| {
                // Free before this resource starts, and big enough.
                slot_last < first && slot_size >= size
            });
            #[allow(clippy::cast_possible_truncation)]
            if let Some(i) = found {
                slots[i].0 = last;
                assignments.insert(res, i as u32);
            } else {
                assignments.insert(res, slots.len() as u32);
                slots.push((last, size));
            }
        }

        let peak = slots.iter().map(|&(_, size)| size).sum();
        (assignments, peak)
    }
}

/// A compiled frame: an order, and what it concluded along the way.
#[derive(Clone, Debug)]
pub struct CompiledGraph {
    pass_names: Vec<String>,
    resource_names: Vec<String>,
    order: Vec<PassId>,
    culled: Vec<PassId>,
    lifetimes: HashMap<ResourceId, (usize, usize)>,
    assignments: HashMap<ResourceId, u32>,
    peak_bytes: u64,
}

impl CompiledGraph {
    /// Passes to execute, in order.
    #[must_use]
    pub fn order(&self) -> &[PassId] {
        &self.order
    }

    /// Passes that were culled because nothing consumes their output.
    #[must_use]
    pub fn culled(&self) -> &[PassId] {
        &self.culled
    }

    /// A pass's name, for traces and errors.
    #[must_use]
    pub fn pass_name(&self, pass: PassId) -> &str {
        self.pass_names.get(pass.index() as usize).map_or("<unknown>", String::as_str)
    }

    /// A resource's name.
    #[must_use]
    pub fn resource_name(&self, resource: ResourceId) -> &str {
        self.resource_names.get(resource.index() as usize).map_or("<unknown>", String::as_str)
    }

    /// First and last execution step a resource is live for.
    #[must_use]
    pub fn lifetime(&self, resource: ResourceId) -> Option<(usize, usize)> {
        self.lifetimes.get(&resource).copied()
    }

    /// Which memory slot a transient resource was placed in.
    ///
    /// Two resources sharing a slot share an allocation.
    #[must_use]
    pub fn memory_slot(&self, resource: ResourceId) -> Option<u32> {
        self.assignments.get(&resource).copied()
    }

    /// Total transient memory after aliasing.
    #[must_use]
    pub const fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }

    /// Number of distinct memory slots allocated.
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.assignments.values().collect::<std::collections::HashSet<_>>().len()
    }

    /// Executes the compiled order, calling `run` with each pass in turn.
    ///
    /// The graph decides *what* runs and in what order; the caller decides what
    /// running means. That split is what keeps this crate free of any graphics
    /// dependency.
    pub fn execute<F: FnMut(PassId, &str)>(&self, mut run: F) {
        for &pass in &self.order {
            run(pass, self.pass_name(pass));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(w: u32, h: u32) -> ResourceDesc {
        ResourceDesc::texture(w, h, 4)
    }

    #[test]
    fn producers_run_before_consumers() {
        let mut fg = FrameGraph::new();
        let depth = fg.create("depth", tex(64, 64));
        let color = fg.create("color", tex(64, 64));

        // Declared consumer-first, to prove the order comes from the
        // dependencies rather than from declaration order.
        let forward = fg.add_pass("forward").reads(depth).writes(color).build();
        let prepass = fg.add_pass("depth-prepass").writes(depth).build();

        let c = fg.compile(&[color]).unwrap();
        assert_eq!(c.order(), &[prepass, forward]);
    }

    #[test]
    fn a_chain_is_ordered_end_to_end() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(8, 8));
        let b = fg.create("b", tex(8, 8));
        let d = fg.create("d", tex(8, 8));

        let p3 = fg.add_pass("third").reads(b).writes(d).build();
        let p1 = fg.add_pass("first").writes(a).build();
        let p2 = fg.add_pass("second").reads(a).writes(b).build();

        let c = fg.compile(&[d]).unwrap();
        assert_eq!(c.order(), &[p1, p2, p3]);
    }

    #[test]
    fn a_pass_nobody_consumes_is_culled() {
        let mut fg = FrameGraph::new();
        let color = fg.create("color", tex(64, 64));
        let debug = fg.create("debug-overlay", tex(64, 64));

        let main = fg.add_pass("main").writes(color).build();
        let overlay = fg.add_pass("overlay").writes(debug).build();

        let c = fg.compile(&[color]).unwrap();
        assert_eq!(c.order(), &[main]);
        assert_eq!(c.culled(), &[overlay], "a switched-off overlay should cost nothing");
    }

    #[test]
    fn culling_is_transitive() {
        let mut fg = FrameGraph::new();
        let color = fg.create("color", tex(16, 16));
        let a = fg.create("a", tex(16, 16));
        let b = fg.create("b", tex(16, 16));

        let main = fg.add_pass("main").writes(color).build();
        fg.add_pass("dead-1").writes(a).build();
        fg.add_pass("dead-2").reads(a).writes(b).build();

        let c = fg.compile(&[color]).unwrap();
        assert_eq!(c.order(), &[main]);
        assert_eq!(c.culled().len(), 2, "a whole dead branch should go, not just its tip");
    }

    #[test]
    fn a_side_effecting_pass_survives_culling() {
        let mut fg = FrameGraph::new();
        let color = fg.create("color", tex(16, 16));
        let stats = fg.create("stats", ResourceDesc::buffer(256));

        let main = fg.add_pass("main").writes(color).build();
        let readback = fg.add_pass("readback").writes(stats).with_side_effects().build();

        let c = fg.compile(&[color]).unwrap();
        assert!(c.order().contains(&readback), "the graph cannot see why a readback matters");
        assert!(c.order().contains(&main));
        assert!(c.culled().is_empty());
    }

    #[test]
    fn a_cycle_is_reported_with_the_passes_involved() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(8, 8));
        let b = fg.create("b", tex(8, 8));

        fg.add_pass("p").reads(b).writes(a).with_side_effects().build();
        fg.add_pass("q").reads(a).writes(b).with_side_effects().build();

        let err = fg.compile(&[]).unwrap_err();
        match err {
            GraphError::Cycle { ref passes } => {
                assert_eq!(passes.len(), 2, "both passes should be named");
            }
            other => panic!("expected a cycle, got {other:?}"),
        }
        assert!(err.to_string().contains("cycle"), "{err}");
    }

    #[test]
    fn reading_something_nothing_writes_is_an_error() {
        let mut fg = FrameGraph::new();
        let ghost = fg.create("ghost", tex(8, 8));
        fg.add_pass("consumer").reads(ghost).with_side_effects().build();

        let err = fg.compile(&[]).unwrap_err();
        assert!(matches!(err, GraphError::ReadBeforeWrite { .. }), "{err:?}");
        assert!(err.to_string().contains("ghost"), "{err}");
        assert!(err.to_string().contains("import"), "the message should name the remedy: {err}");
    }

    #[test]
    fn reading_an_imported_resource_is_fine() {
        // An imported resource is produced outside the graph.
        let mut fg = FrameGraph::new();
        let swapchain = fg.import("swapchain", tex(1920, 1080));
        let out = fg.create("out", tex(1920, 1080));
        let p = fg.add_pass("blit").reads(swapchain).writes(out).build();

        let c = fg.compile(&[out]).unwrap();
        assert_eq!(c.order(), &[p]);
    }

    #[test]
    fn two_writers_of_one_resource_are_rejected() {
        let mut fg = FrameGraph::new();
        let target = fg.create("target", tex(8, 8));
        fg.add_pass("first").writes(target).build();
        fg.add_pass("second").writes(target).build();

        let err = fg.compile(&[target]).unwrap_err();
        assert!(matches!(err, GraphError::AmbiguousWriter { .. }), "{err:?}");
        assert!(err.to_string().contains("ReadWrite"), "the message should name the fix: {err}");
    }

    #[test]
    fn read_write_chains_without_ambiguity() {
        let mut fg = FrameGraph::new();
        let buf = fg.create("accumulator", ResourceDesc::buffer(1024));
        let init = fg.add_pass("init").writes(buf).build();
        let acc = fg.add_pass("accumulate").read_writes(buf).build();

        let c = fg.compile(&[buf]).unwrap();
        assert_eq!(c.order(), &[init, acc], "read-modify-write orders after the producer");
    }

    #[test]
    fn the_producer_runs_first_even_when_declared_last() {
        // A caller may declare the consumer first. The producer of a
        // resource's contents must still run before anything that modifies
        // them.
        let mut fg = FrameGraph::new();
        let target = fg.create("target", tex(8, 8));
        let modify = fg.add_pass("modify").read_writes(target).build();
        let produce = fg.add_pass("produce").writes(target).build();

        let c = fg.compile(&[target]).unwrap();
        assert_eq!(c.order(), &[produce, modify], "the producer must come first");
    }

    #[test]
    fn several_read_write_passes_chain_without_a_cycle() {
        // Each reads what the previous wrote. Pointing every reader at the
        // LAST writer would make them depend on passes that run after them.
        let mut fg = FrameGraph::new();
        let color = fg.create("color", tex(8, 8));
        let depth = fg.create("depth", tex(8, 8));

        let c0 = fg.add_pass("clear-color").writes(color).build();
        let c1 = fg.add_pass("clear-depth").writes(depth).build();
        let near = fg.add_pass("near").read_writes(color).read_writes(depth).build();
        let far = fg.add_pass("far").read_writes(color).read_writes(depth).build();

        let compiled = fg.compile(&[color]).expect("this is not a cycle");
        let pos = |p| compiled.order().iter().position(|&x| x == p).unwrap();
        assert!(pos(c0) < pos(near));
        assert!(pos(c1) < pos(near));
        assert!(pos(near) < pos(far), "read-modify-write chains in declaration order");
    }

    #[test]
    fn lifetimes_span_first_write_to_last_read() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(8, 8));
        let b = fg.create("b", tex(8, 8));
        let c_res = fg.create("c", tex(8, 8));

        fg.add_pass("p0").writes(a).build();
        fg.add_pass("p1").reads(a).writes(b).build();
        fg.add_pass("p2").reads(b).writes(c_res).build();

        let compiled = fg.compile(&[c_res]).unwrap();
        assert_eq!(compiled.lifetime(a), Some((0, 1)), "a dies once p1 has read it");
        assert_eq!(compiled.lifetime(b), Some((1, 2)));
        assert_eq!(compiled.lifetime(c_res), Some((2, 2)));
    }

    #[test]
    fn disjoint_lifetimes_share_memory() {
        // The point of transient aliasing: two big targets used in different
        // halves of the frame should cost one allocation, not two.
        let mut fg = FrameGraph::new();
        let early = fg.create("early", tex(1024, 1024));
        let mid = fg.create("mid", tex(1024, 1024));
        let late = fg.create("late", tex(1024, 1024));

        fg.add_pass("p0").writes(early).build();
        fg.add_pass("p1").reads(early).writes(mid).build();
        fg.add_pass("p2").reads(mid).writes(late).build();

        let c = fg.compile(&[late]).unwrap();
        // early is live [0,1], mid [1,2], late [2,2]. early and late never
        // overlap, so they can share.
        assert_eq!(c.memory_slot(early), c.memory_slot(late), "early and late should alias");
        assert_ne!(c.memory_slot(early), c.memory_slot(mid), "overlapping lifetimes cannot");
        assert_eq!(c.slot_count(), 2, "three resources should need two slots");

        let one = tex(1024, 1024).byte_size();
        assert_eq!(c.peak_bytes(), one * 2, "peak should be two targets, not three");
    }

    #[test]
    fn overlapping_lifetimes_never_share_memory() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(256, 256));
        let b = fg.create("b", tex(256, 256));
        let out = fg.create("out", tex(256, 256));

        fg.add_pass("pa").writes(a).build();
        fg.add_pass("pb").writes(b).build();
        fg.add_pass("combine").reads(a).reads(b).writes(out).build();

        let c = fg.compile(&[out]).unwrap();
        assert_ne!(c.memory_slot(a), c.memory_slot(b), "both are live at 'combine'");
    }

    #[test]
    fn imported_resources_are_never_aliased() {
        let mut fg = FrameGraph::new();
        let swap = fg.import("swapchain", tex(1920, 1080));
        let temp = fg.create("temp", tex(1920, 1080));
        fg.add_pass("p0").writes(temp).build();
        fg.add_pass("p1").reads(temp).writes(swap).build();

        let c = fg.compile(&[swap]).unwrap();
        assert_eq!(c.memory_slot(swap), None, "the graph does not own an imported resource");
        assert!(c.memory_slot(temp).is_some());
    }

    #[test]
    fn compilation_is_deterministic() {
        // The same graph must always produce the same schedule, or a frame
        // becomes unreproducible and so does any bug in it.
        let build = || {
            let mut fg = FrameGraph::new();
            let a = fg.create("a", tex(32, 32));
            let b = fg.create("b", tex(32, 32));
            let c = fg.create("c", tex(32, 32));
            let out = fg.create("out", tex(32, 32));
            fg.add_pass("pa").writes(a).build();
            fg.add_pass("pb").writes(b).build();
            fg.add_pass("pc").writes(c).build();
            fg.add_pass("sink").reads(a).reads(b).reads(c).writes(out).build();
            fg.compile(&[out]).unwrap()
        };
        let first = build();
        for _ in 0..20 {
            assert_eq!(build().order(), first.order());
        }
    }

    #[test]
    fn execute_visits_every_pass_in_order() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(8, 8));
        let out = fg.create("out", tex(8, 8));
        fg.add_pass("first").writes(a).build();
        fg.add_pass("second").reads(a).writes(out).build();

        let c = fg.compile(&[out]).unwrap();
        let mut seen = Vec::new();
        c.execute(|_, name| seen.push(name.to_owned()));
        assert_eq!(seen, vec!["first", "second"]);
    }

    #[test]
    fn an_empty_graph_compiles_to_nothing() {
        let fg = FrameGraph::new();
        let c = fg.compile(&[]).unwrap();
        assert!(c.order().is_empty());
        assert_eq!(c.peak_bytes(), 0);
    }

    #[test]
    fn requesting_an_output_nothing_writes_culls_everything() {
        let mut fg = FrameGraph::new();
        let a = fg.create("a", tex(8, 8));
        let orphan = fg.create("orphan", tex(8, 8));
        fg.add_pass("p").writes(a).build();

        let c = fg.compile(&[orphan]).unwrap();
        assert!(c.order().is_empty(), "nothing produces the requested output");
        assert_eq!(c.culled().len(), 1);
    }

    #[test]
    fn a_realistic_frame_culls_and_aliases() {
        let mut fg = FrameGraph::new();
        let swapchain = fg.import("swapchain", tex(1920, 1080));
        let depth = fg.create("depth", tex(1920, 1080));
        let gbuffer = fg.create("gbuffer", tex(1920, 1080));
        let shadow = fg.create("shadow", tex(2048, 2048));
        let lit = fg.create("lit", tex(1920, 1080));
        let bloom = fg.create("bloom", tex(960, 540));
        let debug = fg.create("debug", tex(1920, 1080));

        fg.add_pass("shadow-map").writes(shadow).build();
        fg.add_pass("depth-prepass").writes(depth).build();
        fg.add_pass("gbuffer").reads(depth).writes(gbuffer).build();
        fg.add_pass("lighting").reads(gbuffer).reads(shadow).writes(lit).build();
        fg.add_pass("bloom").reads(lit).writes(bloom).build();
        fg.add_pass("composite").reads(lit).reads(bloom).writes(swapchain).build();
        let overlay = fg.add_pass("debug-overlay").writes(debug).build();

        let c = fg.compile(&[swapchain]).unwrap();

        assert_eq!(c.order().len(), 6, "six passes contribute to the swapchain");
        assert_eq!(c.culled(), &[overlay], "the debug overlay is off, so it is free");

        // Ordering constraints that must hold whatever schedule was chosen.
        let pos = |name: &str| c.order().iter().position(|&p| c.pass_name(p) == name).unwrap();
        assert!(pos("depth-prepass") < pos("gbuffer"));
        assert!(pos("gbuffer") < pos("lighting"));
        assert!(pos("shadow-map") < pos("lighting"));
        assert!(pos("lighting") < pos("bloom"));
        assert!(pos("bloom") < pos("composite"));

        // Shadow is live [0..3]; bloom only [4..5]. They should share.
        assert!(c.peak_bytes() > 0);
        assert!(
            c.slot_count() < 5,
            "aliasing should save at least one allocation, used {}",
            c.slot_count()
        );
    }
}
