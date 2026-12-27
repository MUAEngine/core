// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Mesh construction.
//!
//! A [`MeshBuilder`] accumulates vertices and indices; the generators below
//! build common shapes with it. Every generator is deterministic — same
//! parameters, byte-identical mesh.

use crate::noise::Fbm;
use mua_math::{Vec2, Vec3};

/// Triangle geometry in structure-of-arrays form.
///
/// Separate arrays rather than an array of vertex structs, because a pass that
/// needs only positions — shadow rendering, collision, bounds — should not pull
/// normals and texture coordinates through the cache with them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    /// Vertex positions.
    pub positions: Vec<Vec3>,
    /// Vertex normals, unit length. Same length as `positions`.
    pub normals: Vec<Vec3>,
    /// Texture coordinates. Same length as `positions`.
    pub uvs: Vec<Vec2>,
    /// Triangle indices, three per triangle, counter-clockwise front faces.
    pub indices: Vec<u32>,
}

impl Mesh {
    /// Number of vertices.
    #[inline]
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles.
    #[inline]
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Axis-aligned bounds, or `None` when empty.
    #[must_use]
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.positions.first()?;
        Some(self.positions.iter().fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p))))
    }

    /// Checks internal consistency.
    ///
    /// Returns a description of the first problem found, or `None` when the
    /// mesh is well formed. Used by tests and by the asset pipeline — a mesh
    /// that fails this would produce undefined behaviour on a GPU.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        let n = self.positions.len();
        if self.normals.len() != n {
            return Some(format!("normals length {} != positions length {n}", self.normals.len()));
        }
        if self.uvs.len() != n {
            return Some(format!("uvs length {} != positions length {n}", self.uvs.len()));
        }
        if self.indices.len() % 3 != 0 {
            return Some(format!("index count {} is not a multiple of 3", self.indices.len()));
        }
        if let Some(&bad) = self.indices.iter().find(|&&i| i as usize >= n) {
            return Some(format!("index {bad} is out of range for {n} vertices"));
        }
        if let Some((i, _)) = self
            .normals
            .iter()
            .enumerate()
            .find(|(_, v)| !v.length().is_finite() || (v.length() - 1.0).abs() > 1.0e-3)
        {
            return Some(format!("normal {i} is not unit length ({})", self.normals[i].length()));
        }
        if let Some((i, _)) = self
            .positions
            .iter()
            .enumerate()
            .find(|(_, p)| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
        {
            return Some(format!("position {i} is not finite"));
        }
        None
    }
}

/// Accumulates mesh data.
///
/// # Example
///
/// ```
/// use mua_procgen::MeshBuilder;
/// use mua_math::{Vec2, Vec3};
///
/// let mut b = MeshBuilder::new();
/// let a = b.push_vertex(Vec3::new(0.0, 0.0, 0.0), Vec3::Z, Vec2::new(0.0, 0.0));
/// let c = b.push_vertex(Vec3::new(1.0, 0.0, 0.0), Vec3::Z, Vec2::new(1.0, 0.0));
/// let d = b.push_vertex(Vec3::new(0.0, 1.0, 0.0), Vec3::Z, Vec2::new(0.0, 1.0));
/// b.push_triangle(a, c, d);
///
/// let mesh = b.build();
/// assert_eq!(mesh.triangle_count(), 1);
/// assert!(mesh.validate().is_none());
/// ```
#[derive(Clone, Debug, Default)]
pub struct MeshBuilder {
    mesh: Mesh,
}

impl MeshBuilder {
    /// An empty builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with capacity reserved.
    #[must_use]
    pub fn with_capacity(vertices: usize, triangles: usize) -> Self {
        Self {
            mesh: Mesh {
                positions: Vec::with_capacity(vertices),
                normals: Vec::with_capacity(vertices),
                uvs: Vec::with_capacity(vertices),
                indices: Vec::with_capacity(triangles * 3),
            },
        }
    }

    /// Appends a vertex and returns its index.
    ///
    /// # Panics
    ///
    /// Panics if the mesh would exceed `u32::MAX` vertices.
    pub fn push_vertex(&mut self, position: Vec3, normal: Vec3, uv: Vec2) -> u32 {
        let i = u32::try_from(self.mesh.positions.len()).expect("mesh exceeded u32::MAX vertices");
        self.mesh.positions.push(position);
        self.mesh.normals.push(normal);
        self.mesh.uvs.push(uv);
        i
    }

    /// Appends a triangle. Winding is counter-clockwise for a front face.
    pub fn push_triangle(&mut self, a: u32, b: u32, c: u32) {
        self.mesh.indices.extend_from_slice(&[a, b, c]);
    }

    /// Appends a quad as two triangles, counter-clockwise.
    pub fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_triangle(a, b, c);
        self.push_triangle(a, c, d);
    }

    /// Recomputes normals by area-weighted averaging of adjacent faces.
    ///
    /// Area weighting rather than a plain average, because an unweighted mean
    /// lets a sliver triangle distort the normal of a vertex it barely touches.
    pub fn recompute_normals(&mut self) {
        self.mesh.normals.fill(Vec3::ZERO);
        for tri in self.mesh.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) =
                (self.mesh.positions[i0], self.mesh.positions[i1], self.mesh.positions[i2]);
            // Cross product magnitude is twice the triangle area, so an
            // un-normalized face normal is already area-weighted.
            let face = (p1 - p0).cross(p2 - p0);
            self.mesh.normals[i0] += face;
            self.mesh.normals[i1] += face;
            self.mesh.normals[i2] += face;
        }
        for n in &mut self.mesh.normals {
            *n = n.normalize();
            if n.length_squared() < 0.5 {
                // Degenerate: every adjacent face was zero-area.
                *n = Vec3::Y;
            }
        }
    }

    /// Finishes and returns the mesh.
    #[must_use]
    pub fn build(self) -> Mesh {
        self.mesh
    }

    /// Borrows the mesh under construction.
    #[must_use]
    pub const fn mesh(&self) -> &Mesh {
        &self.mesh
    }
}

/// A flat grid in the XZ plane, centred on the origin.
///
/// `cols` and `rows` are cell counts, so the mesh has `(cols+1) * (rows+1)`
/// vertices.
#[must_use]
pub fn grid(cols: u32, rows: u32, cell_size: f32) -> Mesh {
    terrain_grid_with(cols, rows, cell_size, |_, _| 0.0)
}

/// A grid displaced by fractal noise — a heightmap terrain.
///
/// `amplitude` scales the noise, which is in `[-1, 1]`, so the surface spans
/// roughly `[-amplitude, amplitude]`.
#[must_use]
pub fn terrain_grid(cols: u32, rows: u32, cell_size: f32, fbm: &Fbm, amplitude: f32) -> Mesh {
    terrain_grid_with(cols, rows, cell_size, |x, z| fbm.sample_2d(x, z) * amplitude)
}

/// A grid displaced by an arbitrary height function.
///
/// `height` receives **world-space** XZ, so a chunked world can call this per
/// chunk with the chunk's world offset and the seams will match — the height
/// function is sampled at the same coordinates either way.
///
/// # Panics
///
/// Panics if the grid would exceed `u32::MAX` vertices.
#[must_use]
pub fn terrain_grid_with<F>(cols: u32, rows: u32, cell_size: f32, height: F) -> Mesh
where
    F: Fn(f32, f32) -> f32,
{
    let (vx, vz) = (cols + 1, rows + 1);
    let mut b = MeshBuilder::with_capacity((vx * vz) as usize, (cols * rows * 2) as usize);

    let half_w = cols as f32 * cell_size * 0.5;
    let half_d = rows as f32 * cell_size * 0.5;

    for z in 0..vz {
        for x in 0..vx {
            let wx = x as f32 * cell_size - half_w;
            let wz = z as f32 * cell_size - half_d;
            let wy = height(wx, wz);
            b.push_vertex(
                Vec3::new(wx, wy, wz),
                Vec3::Y, // replaced by recompute_normals below
                Vec2::new(x as f32 / cols.max(1) as f32, z as f32 / rows.max(1) as f32),
            );
        }
    }

    for z in 0..rows {
        for x in 0..cols {
            let i = z * vx + x;
            // Counter-clockwise when viewed from +Y.
            b.push_quad(i, i + vx, i + vx + 1, i + 1);
        }
    }

    b.recompute_normals();
    b.build()
}

/// An axis-aligned cube centred on the origin, with flat per-face normals.
///
/// 24 vertices rather than 8: a cube's corners need a different normal per
/// face, so sharing them would smooth the edges away.
#[must_use]
pub fn cube(size: f32) -> Mesh {
    let h = size * 0.5;
    let mut b = MeshBuilder::with_capacity(24, 12);

    // (normal, four corners counter-clockwise when seen from outside)
    let faces: [(Vec3, [Vec3; 4]); 6] = [
        (
            Vec3::new(0.0, 0.0, 1.0),
            [Vec3::new(-h, -h, h), Vec3::new(h, -h, h), Vec3::new(h, h, h), Vec3::new(-h, h, h)],
        ),
        (
            Vec3::new(0.0, 0.0, -1.0),
            [
                Vec3::new(h, -h, -h),
                Vec3::new(-h, -h, -h),
                Vec3::new(-h, h, -h),
                Vec3::new(h, h, -h),
            ],
        ),
        (
            Vec3::new(1.0, 0.0, 0.0),
            [Vec3::new(h, -h, h), Vec3::new(h, -h, -h), Vec3::new(h, h, -h), Vec3::new(h, h, h)],
        ),
        (
            Vec3::new(-1.0, 0.0, 0.0),
            [
                Vec3::new(-h, -h, -h),
                Vec3::new(-h, -h, h),
                Vec3::new(-h, h, h),
                Vec3::new(-h, h, -h),
            ],
        ),
        (
            Vec3::new(0.0, 1.0, 0.0),
            [Vec3::new(-h, h, h), Vec3::new(h, h, h), Vec3::new(h, h, -h), Vec3::new(-h, h, -h)],
        ),
        (
            Vec3::new(0.0, -1.0, 0.0),
            [
                Vec3::new(-h, -h, -h),
                Vec3::new(h, -h, -h),
                Vec3::new(h, -h, h),
                Vec3::new(-h, -h, h),
            ],
        ),
    ];

    for (normal, corners) in faces {
        let uvs =
            [Vec2::new(0.0, 0.0), Vec2::new(1.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];
        let i0 = b.push_vertex(corners[0], normal, uvs[0]);
        let i1 = b.push_vertex(corners[1], normal, uvs[1]);
        let i2 = b.push_vertex(corners[2], normal, uvs[2]);
        let i3 = b.push_vertex(corners[3], normal, uvs[3]);
        b.push_quad(i0, i1, i2, i3);
    }

    b.build()
}

/// A UV sphere.
///
/// `segments` is the longitude count and `rings` the latitude count; both are
/// clamped to a minimum that produces a closed surface.
#[must_use]
pub fn uv_sphere(radius: f32, segments: u32, rings: u32) -> Mesh {
    let segments = segments.max(3);
    let rings = rings.max(2);
    let mut b = MeshBuilder::with_capacity(
        ((segments + 1) * (rings + 1)) as usize,
        (segments * rings * 2) as usize,
    );

    for ring in 0..=rings {
        let v = ring as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        let (sin_phi, cos_phi) = phi.sin_cos();
        for seg in 0..=segments {
            let u = seg as f32 / segments as f32;
            let theta = u * std::f32::consts::TAU;
            let (sin_theta, cos_theta) = theta.sin_cos();
            let normal = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
            b.push_vertex(normal * radius, normal, Vec2::new(u, v));
        }
    }

    let stride = segments + 1;
    for ring in 0..rings {
        for seg in 0..segments {
            let a = ring * stride + seg;
            let c = a + stride;
            // Skip the degenerate triangles at the poles.
            if ring != 0 {
                b.push_triangle(a, c, a + 1);
            }
            if ring != rings - 1 {
                b.push_triangle(a + 1, c, c + 1);
            }
        }
    }

    b.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_has_the_expected_topology() {
        let m = grid(4, 3, 1.0);
        assert_eq!(m.vertex_count(), 5 * 4, "(cols+1) * (rows+1) vertices");
        assert_eq!(m.triangle_count(), 4 * 3 * 2, "two triangles per cell");
        assert!(m.validate().is_none(), "{:?}", m.validate());
    }

    #[test]
    fn grid_is_centred_on_the_origin() {
        let m = grid(10, 10, 2.0);
        let (lo, hi) = m.bounds().unwrap();
        assert!((lo.x + 10.0).abs() < 1e-4, "lo.x = {}", lo.x);
        assert!((hi.x - 10.0).abs() < 1e-4, "hi.x = {}", hi.x);
        assert!((lo.z + 10.0).abs() < 1e-4);
        assert!((hi.z - 10.0).abs() < 1e-4);
    }

    #[test]
    fn a_flat_grid_has_normals_pointing_up() {
        let m = grid(4, 4, 1.0);
        for (i, n) in m.normals.iter().enumerate() {
            assert!(n.approx_eq(Vec3::Y), "normal {i} = {n:?}, expected +Y");
        }
    }

    #[test]
    fn terrain_is_deterministic() {
        let fbm = Fbm::new(0x00C0_FFEE).octaves(4).frequency(0.1);
        let a = terrain_grid(16, 16, 1.0, &fbm, 3.0);
        let b = terrain_grid(16, 16, 1.0, &Fbm::new(0x00C0_FFEE).octaves(4).frequency(0.1), 3.0);
        assert_eq!(a, b, "same seed and parameters must give a byte-identical mesh");
    }

    #[test]
    fn terrain_respects_its_amplitude() {
        let fbm = Fbm::new(5).octaves(5).frequency(0.08);
        let m = terrain_grid(32, 32, 1.0, &fbm, 4.0);
        let (lo, hi) = m.bounds().unwrap();
        assert!(lo.y >= -4.001, "below amplitude: {}", lo.y);
        assert!(hi.y <= 4.001, "above amplitude: {}", hi.y);
        assert!(hi.y - lo.y > 0.5, "terrain is suspiciously flat: {}", hi.y - lo.y);
        assert!(m.validate().is_none(), "{:?}", m.validate());
    }

    #[test]
    fn terrain_normals_are_unit_length_and_varied() {
        let fbm = Fbm::new(11).octaves(4).frequency(0.15);
        let m = terrain_grid(24, 24, 1.0, &fbm, 5.0);
        for (i, n) in m.normals.iter().enumerate() {
            assert!((n.length() - 1.0).abs() < 1e-3, "normal {i} length {}", n.length());
        }
        // A displaced surface must not have all-identical normals.
        let varied = m.normals.iter().filter(|n| !n.approx_eq(Vec3::Y)).count();
        assert!(varied > m.normals.len() / 2, "normals were not recomputed: {varied} varied");
    }

    #[test]
    fn chunked_terrain_seams_match() {
        // The property that makes an infinite world possible: generating a
        // region as four chunks must place the shared edge vertices identically.
        let fbm = Fbm::new(0xABCD_u64).octaves(4).frequency(0.1);
        let height = |x: f32, z: f32| fbm.sample_2d(x, z) * 3.0;

        // One 16x16 grid of cell size 1, spanning -8..8.
        let whole = terrain_grid_with(16, 16, 1.0, height);

        // The same area as the left half, 8x16 spanning -8..0, by offsetting
        // the height function's sample point.
        let left = terrain_grid_with(8, 16, 1.0, |x, z| height(x - 4.0, z));

        // The left chunk's x=+4 edge (world x=0) must match the whole grid's
        // x=0 column.
        let edge_left: Vec<f32> =
            left.positions.iter().filter(|p| (p.x - 4.0).abs() < 1e-4).map(|p| p.y).collect();
        let edge_whole: Vec<f32> =
            whole.positions.iter().filter(|p| p.x.abs() < 1e-4).map(|p| p.y).collect();

        assert_eq!(edge_left.len(), 17, "expected one vertex per row on the seam");
        assert_eq!(edge_left, edge_whole, "chunk seam heights do not match the whole field");
    }

    #[test]
    fn cube_has_flat_per_face_normals() {
        let m = cube(2.0);
        assert_eq!(m.vertex_count(), 24, "a cube needs 24 vertices for hard edges");
        assert_eq!(m.triangle_count(), 12);
        assert!(m.validate().is_none(), "{:?}", m.validate());

        let (lo, hi) = m.bounds().unwrap();
        assert!(lo.approx_eq(Vec3::new(-1.0, -1.0, -1.0)), "{lo:?}");
        assert!(hi.approx_eq(Vec3::new(1.0, 1.0, 1.0)), "{hi:?}");

        // Exactly six distinct normals, four vertices each.
        for axis in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
            let n = m.normals.iter().filter(|v| v.approx_eq(axis)).count();
            assert_eq!(n, 4, "expected 4 vertices with normal {axis:?}, found {n}");
        }
    }

    #[test]
    fn cube_faces_wind_outward() {
        // Each face's geometric normal must agree with its stored normal; if a
        // face were wound backwards it would be culled at render time.
        let m = cube(2.0);
        for tri in m.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let face = (m.positions[i1] - m.positions[i0])
                .cross(m.positions[i2] - m.positions[i0])
                .normalize();
            let stored = m.normals[i0];
            assert!(face.dot(stored) > 0.9, "face wound inward: {face:?} vs {stored:?}");
        }
    }

    #[test]
    fn sphere_vertices_lie_on_the_sphere() {
        let r = 2.5;
        let m = uv_sphere(r, 24, 16);
        assert!(m.validate().is_none(), "{:?}", m.validate());
        for (i, p) in m.positions.iter().enumerate() {
            assert!((p.length() - r).abs() < 1e-3, "vertex {i} at radius {}", p.length());
        }
        // For a sphere centred at the origin, the normal is the normalized
        // position.
        for (i, (p, n)) in m.positions.iter().zip(m.normals.iter()).enumerate() {
            assert!(p.normalize().approx_eq(*n), "normal {i} disagrees with position");
        }
    }

    #[test]
    fn sphere_degenerate_parameters_are_clamped() {
        let m = uv_sphere(1.0, 0, 0);
        assert!(m.validate().is_none(), "{:?}", m.validate());
        assert!(m.triangle_count() > 0);
    }

    #[test]
    fn validate_catches_a_broken_mesh() {
        let mut m = cube(1.0);
        m.indices.push(9999);
        assert!(m.validate().is_some(), "an out-of-range index should be caught");

        let mut m = cube(1.0);
        m.normals.pop();
        assert!(m.validate().is_some(), "a length mismatch should be caught");

        let mut m = cube(1.0);
        m.normals[0] = Vec3::new(5.0, 0.0, 0.0);
        assert!(m.validate().is_some(), "a non-unit normal should be caught");
    }

    #[test]
    fn empty_mesh_has_no_bounds() {
        assert!(Mesh::default().bounds().is_none());
        assert!(Mesh::default().validate().is_none(), "an empty mesh is well formed");
    }
}
