//! Face-based unstructured 2D mesh (`UnstructuredMesh`).
//!
//! This is the single engineering path of the project: every feature
//! (non-structured geometry, post-processing, transient PIMPLE, MRF) is built
//! on this representation. Cells are polygons (Tri3, Quad4, or general
//! polygons from Gmsh), faces carry an owner cell and, for interior faces, a
//! neighbour cell. Boundary faces belong to named patches with a boundary
//! condition. Geometry (centres, volumes, face area vectors `Sf`, non-
//! orthogonal decomposition data) is precomputed once.

use std::collections::HashMap;

use crate::error::{CoreError, CoreResult};

/// Boundary condition attached to a patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryCondition {
    /// No-slip / moving wall with prescribed velocity.
    Wall {
        /// Wall velocity `[u, v]`.
        velocity: [f64; 2],
    },
    /// Velocity inlet with prescribed (uniform) velocity. Spatially varying
    /// inlets are supplied per-face through the solver's inlet profile hook.
    Inlet {
        /// Inlet velocity `[u, v]`.
        velocity: [f64; 2],
    },
    /// Pressure outlet with `inletOutlet` backflow stabilisation: where the
    /// outlet face flux is locally reversed (`F_f < 0`) the inflow velocity
    /// is set to zero instead of extrapolating the interior cell velocity.
    PressureOutlet {
        /// Static pressure at the outlet.
        pressure: f64,
    },
    /// Symmetry plane (zero normal flux, zero normal gradient).
    Symmetry,
    /// Rigidly rotating wall: `u_w = omega x (x - centre)` evaluated per
    /// face (Phase 5 MRF blades / Taylor-Couette inner cylinder). The
    /// continuity (absolute swept) flux is `rho (omega x r_w) . S_w` —
    /// never hardcoded to zero — while the momentum convective flux
    /// relative to the wall is exactly zero (impermeable solid).
    RotatingWall {
        /// Rotation centre `[x, y]`.
        centre: [f64; 2],
        /// Angular velocity about z [rad/s].
        omega: f64,
    },
}

impl BoundaryCondition {
    /// Whether this is a solid wall (fixed/moving or rotating).
    pub fn is_wall(&self) -> bool {
        matches!(
            self,
            BoundaryCondition::Wall { .. } | BoundaryCondition::RotatingWall { .. }
        )
    }

    /// Prescribed velocity at a point on the boundary, when the condition
    /// is Dirichlet (wall / rotating wall / inlet).
    pub fn velocity_at(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        match *self {
            BoundaryCondition::Wall { velocity } | BoundaryCondition::Inlet { velocity } => {
                Some(velocity)
            }
            BoundaryCondition::RotatingWall { centre, omega } => Some([
                -omega * (point[1] - centre[1]),
                omega * (point[0] - centre[0]),
            ]),
            BoundaryCondition::PressureOutlet { .. } | BoundaryCondition::Symmetry => None,
        }
    }
}

/// A named set of cells (one Gmsh 2D physical surface). Zones form a
/// partition of the mesh: every cell belongs to exactly one zone
/// (full coverage, no overlap — validated at construction).
#[derive(Debug, Clone, PartialEq)]
pub struct CellZone {
    /// Zone name (e.g. `"fluid"`, `"rotor"`, `"stator"`).
    pub name: String,
    /// Cell indices belonging to this zone.
    pub cells: Vec<usize>,
}

/// A named boundary patch.
#[derive(Debug, Clone, PartialEq)]
pub struct Patch {
    /// Patch name (e.g. `"lid"`, `"inlet"`, `"cylinder"`).
    pub name: String,
    /// Boundary condition on this patch.
    pub bc: BoundaryCondition,
}

impl Patch {
    /// Convenience constructor.
    pub fn new(name: impl Into<String>, bc: BoundaryCondition) -> Self {
        Self {
            name: name.into(),
            bc,
        }
    }
}

/// One mesh face. `Sf` points from owner towards neighbour (outward for
/// boundary faces).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Face {
    /// Owner cell index.
    pub owner: usize,
    /// Neighbour cell index, or `None` on the boundary.
    pub neighbour: Option<usize>,
    /// Patch index for boundary faces.
    pub patch: Option<usize>,
    /// Face nodes `[a, b]`.
    pub nodes: [usize; 2],
    /// Face centre.
    pub centre: [f64; 2],
    /// Area vector `Sf = n * |Sf|` (unit depth), owner -> neighbour.
    pub sf: [f64; 2],
    /// Face area (length in 2D, unit depth).
    pub area: f64,
    /// Vector from owner centre to neighbour centre (boundary: owner centre
    /// to face centre).
    pub d: [f64; 2],
    /// Over-relaxed non-orthogonal decomposition coefficient:
    /// `Sf = alpha * d + k`, diffusion flux uses `alpha * (phi_N - phi_P)`
    /// implicitly plus the explicit correction `k . grad(phi)_f`.
    pub alpha: f64,
    /// Non-orthogonal correction vector `k = Sf - alpha * d`.
    pub k: [f64; 2],
    /// Linear interpolation factor for the face centre between owner and
    /// neighbour centres: `phi_f = g * phi_P + (1 - g) * phi_N` where `g`
    /// is based on distances along `d` (1.0 on the boundary).
    pub interp_g: f64,
    /// Non-orthogonality angle [degrees] between `Sf` and `d`.
    pub non_orthogonality_deg: f64,
}

/// Face-based unstructured mesh with precomputed geometry.
#[derive(Debug, Clone)]
pub struct UnstructuredMesh {
    nodes: Vec<[f64; 2]>,
    cells: Vec<Vec<usize>>,
    cell_centres: Vec<[f64; 2]>,
    cell_volumes: Vec<f64>,
    faces: Vec<Face>,
    patches: Vec<Patch>,
    /// Face indices per cell.
    cell_faces: Vec<Vec<usize>>,
    /// Face-neighbour cells per cell (interior adjacency).
    cell_neighbours: Vec<Vec<usize>>,
    /// Boundary face indices per patch.
    patch_faces: Vec<Vec<usize>>,
    /// Cell zones partitioning the mesh (single `"fluid"` zone for
    /// single-region meshes).
    cell_zones: Vec<CellZone>,
    /// Zone index per cell.
    cell_zone_of: Vec<usize>,
}

fn polygon_centroid_area(nodes: &[[f64; 2]], cell: &[usize]) -> ([f64; 2], f64) {
    let mut cross_sum = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    let m = cell.len();
    for i in 0..m {
        let a = nodes[cell[i]];
        let b = nodes[cell[(i + 1) % m]];
        let cross = a[0] * b[1] - b[0] * a[1];
        cross_sum += cross;
        cx += (a[0] + b[0]) * cross;
        cy += (a[1] + b[1]) * cross;
    }
    let area = 0.5 * cross_sum;
    if area.abs() < 1.0e-300 {
        // Degenerate; caller validates volume > 0.
        return ([0.0, 0.0], area);
    }
    ([cx / (6.0 * area), cy / (6.0 * area)], area)
}

impl UnstructuredMesh {
    /// Build a mesh from nodes, polygonal cells (counter-clockwise) and
    /// boundary faces given as `(node_a, node_b, patch_index)`.
    ///
    /// Interior faces are discovered from shared cell edges; every cell edge
    /// must be either shared by exactly two cells or listed as a boundary
    /// face. This is the constructor the Gmsh reader (Phase 2) will feed.
    pub fn from_cells(
        nodes: Vec<[f64; 2]>,
        cells: Vec<Vec<usize>>,
        patches: Vec<Patch>,
        boundary_faces: &[(usize, usize, usize)],
    ) -> CoreResult<Self> {
        let n = cells.len();
        Self::from_cells_with_zones(
            nodes,
            cells,
            patches,
            boundary_faces,
            vec!["fluid".to_owned()],
            vec![0; n],
        )
    }

    /// Like [`UnstructuredMesh::from_cells`], with an explicit cell-zone
    /// partition: `zone_names` plus one zone index per cell
    /// (`cell_zone_of`). Validates full coverage (one index per cell),
    /// no overlap (a cell has exactly one index by construction), unique
    /// non-empty zone names, and that every zone owns at least one cell.
    /// This is the constructor the Gmsh reader feeds for multi-region
    /// (MRF) meshes; single-region meshes keep the default `"fluid"` zone.
    pub fn from_cells_with_zones(
        nodes: Vec<[f64; 2]>,
        cells: Vec<Vec<usize>>,
        patches: Vec<Patch>,
        boundary_faces: &[(usize, usize, usize)],
        zone_names: Vec<String>,
        cell_zone_of: Vec<usize>,
    ) -> CoreResult<Self> {
        if zone_names.is_empty() {
            return Err(CoreError::Numerical(
                "mesh must declare at least one cell zone".to_owned(),
            ));
        }
        if cell_zone_of.len() != cells.len() {
            return Err(CoreError::Numerical(format!(
                "cell zone coverage incomplete: {} zone assignments for {} cells",
                cell_zone_of.len(),
                cells.len()
            )));
        }
        for (i, name) in zone_names.iter().enumerate() {
            if name.trim().is_empty() {
                return Err(CoreError::Numerical(
                    "cell zone name must not be empty".to_owned(),
                ));
            }
            if zone_names[..i].contains(name) {
                return Err(CoreError::Numerical(format!(
                    "duplicate cell zone name `{name}`"
                )));
            }
        }
        let mut cell_zones: Vec<CellZone> = zone_names
            .into_iter()
            .map(|name| CellZone {
                name,
                cells: Vec::new(),
            })
            .collect();
        for (ci, &zone) in cell_zone_of.iter().enumerate() {
            let Some(entry) = cell_zones.get_mut(zone) else {
                return Err(CoreError::Numerical(format!(
                    "cell {ci} references missing cell zone {zone}"
                )));
            };
            entry.cells.push(ci);
        }
        for zone in &cell_zones {
            if zone.cells.is_empty() {
                return Err(CoreError::Numerical(format!(
                    "cell zone `{}` owns no cells",
                    zone.name
                )));
            }
        }
        if cells.is_empty() {
            return Err(CoreError::Numerical("mesh has no cells".to_owned()));
        }
        let mut cell_centres = Vec::with_capacity(cells.len());
        let mut cell_volumes = Vec::with_capacity(cells.len());
        for (ci, cell) in cells.iter().enumerate() {
            if cell.len() < 3 {
                return Err(CoreError::Numerical(format!(
                    "cell {ci} has fewer than 3 nodes"
                )));
            }
            for &nd in cell {
                if nd >= nodes.len() {
                    return Err(CoreError::Numerical(format!(
                        "cell {ci} references missing node {nd}"
                    )));
                }
            }
            let (centre, area) = polygon_centroid_area(&nodes, cell);
            if area <= 0.0 || area.is_nan() {
                return Err(CoreError::Numerical(format!(
                    "cell {ci} has non-positive signed area {area} (nodes must be counter-clockwise)"
                )));
            }
            cell_centres.push(centre);
            cell_volumes.push(area);
        }

        // Map undirected edge -> (cell, directed edge (a,b) as in cell).
        type EdgeIncidence = HashMap<(usize, usize), Vec<(usize, usize, usize)>>;
        let mut edge_map: EdgeIncidence = HashMap::new();
        for (ci, cell) in cells.iter().enumerate() {
            let m = cell.len();
            for i in 0..m {
                let a = cell[i];
                let b = cell[(i + 1) % m];
                let key = if a < b { (a, b) } else { (b, a) };
                edge_map.entry(key).or_default().push((ci, a, b));
            }
        }
        let mut boundary_map: HashMap<(usize, usize), usize> = HashMap::new();
        for &(a, b, patch) in boundary_faces {
            if patch >= patches.len() {
                return Err(CoreError::Numerical(format!(
                    "boundary face references missing patch {patch}"
                )));
            }
            let key = if a < b { (a, b) } else { (b, a) };
            if boundary_map.insert(key, patch).is_some() {
                return Err(CoreError::Numerical(format!(
                    "duplicate boundary face for edge ({a}, {b})"
                )));
            }
        }

        let mut faces: Vec<Face> = Vec::new();
        let mut cell_faces: Vec<Vec<usize>> = vec![Vec::new(); cells.len()];
        let mut cell_neighbours: Vec<Vec<usize>> = vec![Vec::new(); cells.len()];
        let mut patch_faces: Vec<Vec<usize>> = vec![Vec::new(); patches.len()];

        // Deterministic face ordering: sort edges.
        let mut edges: Vec<(usize, usize)> = edge_map.keys().copied().collect();
        edges.sort_unstable();
        for key in edges {
            let incident = &edge_map[&key];
            let (owner, a, b) = incident[0];
            // Edge (a -> b) as traversed by the owner cell (CCW), so the
            // outward area vector is (b-a) rotated by -90 degrees.
            let pa = nodes[a];
            let pb = nodes[b];
            let centre = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
            let sf = [pb[1] - pa[1], -(pb[0] - pa[0])];
            let area = (sf[0] * sf[0] + sf[1] * sf[1]).sqrt();
            if area <= 0.0 || area.is_nan() {
                return Err(CoreError::Numerical(
                    "degenerate zero-length face".to_owned(),
                ));
            }
            let (neighbour, patch) = match incident.len() {
                2 => {
                    if boundary_map.contains_key(&key) {
                        return Err(CoreError::Numerical(format!(
                            "edge ({}, {}) is both interior and boundary",
                            key.0, key.1
                        )));
                    }
                    (Some(incident[1].0), None)
                }
                1 => match boundary_map.get(&key) {
                    Some(&p) => (None, Some(p)),
                    None => {
                        return Err(CoreError::Numerical(format!(
                            "edge ({}, {}) belongs to one cell but has no boundary patch",
                            key.0, key.1
                        )))
                    }
                },
                _ => {
                    return Err(CoreError::Numerical(format!(
                        "edge ({}, {}) shared by {} cells (non-manifold)",
                        key.0,
                        key.1,
                        incident.len()
                    )))
                }
            };
            let d = match neighbour {
                Some(nb) => [
                    cell_centres[nb][0] - cell_centres[owner][0],
                    cell_centres[nb][1] - cell_centres[owner][1],
                ],
                None => [
                    centre[0] - cell_centres[owner][0],
                    centre[1] - cell_centres[owner][1],
                ],
            };
            let sf_dot_d = sf[0] * d[0] + sf[1] * d[1];
            if sf_dot_d <= 0.0 || sf_dot_d.is_nan() {
                return Err(CoreError::Numerical(format!(
                    "face of cell {owner} has Sf.d <= 0 (severely skewed/degenerate cell)"
                )));
            }
            let alpha = area * area / sf_dot_d;
            let k = [sf[0] - alpha * d[0], sf[1] - alpha * d[1]];
            let d_norm = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let cosang = (sf_dot_d / (area * d_norm)).clamp(-1.0, 1.0);
            let non_orthogonality_deg = cosang.acos().to_degrees();
            let interp_g = match neighbour {
                Some(nb) => {
                    // Distance-weighted interpolation along owner->neighbour.
                    let dp = ((centre[0] - cell_centres[owner][0]).powi(2)
                        + (centre[1] - cell_centres[owner][1]).powi(2))
                    .sqrt();
                    let dn = ((centre[0] - cell_centres[nb][0]).powi(2)
                        + (centre[1] - cell_centres[nb][1]).powi(2))
                    .sqrt();
                    if dp + dn > 0.0 {
                        dn / (dp + dn)
                    } else {
                        0.5
                    }
                }
                None => 1.0,
            };
            let face_id = faces.len();
            faces.push(Face {
                owner,
                neighbour,
                patch,
                nodes: [a, b],
                centre,
                sf,
                area,
                d,
                alpha,
                k,
                interp_g,
                non_orthogonality_deg,
            });
            cell_faces[owner].push(face_id);
            if let Some(nb) = neighbour {
                cell_faces[nb].push(face_id);
                cell_neighbours[owner].push(nb);
                cell_neighbours[nb].push(owner);
            }
            if let Some(p) = patch {
                patch_faces[p].push(face_id);
            }
        }
        if boundary_map.len() != patch_faces.iter().map(|v| v.len()).sum::<usize>() {
            return Err(CoreError::Numerical(
                "some listed boundary faces do not belong to any cell".to_owned(),
            ));
        }

        Ok(Self {
            nodes,
            cells,
            cell_centres,
            cell_volumes,
            faces,
            patches,
            cell_faces,
            cell_neighbours,
            patch_faces,
            cell_zones,
            cell_zone_of,
        })
    }

    /// Structured quad grid over the unit square in parameter space, mapped
    /// through `transform(xi, eta)`. Patches are `[west, east, south, north]`.
    ///
    /// Used for validation cases (cavity, skewed cavity, AR=8 cavity,
    /// channel) on the unstructured path — the cells enter the same
    /// face-based machinery as a Gmsh mesh.
    pub fn quad_grid<F>(nx: usize, ny: usize, patches: [Patch; 4], transform: F) -> CoreResult<Self>
    where
        F: Fn(f64, f64) -> [f64; 2],
    {
        if nx == 0 || ny == 0 {
            return Err(CoreError::Numerical(
                "grid dimensions must be > 0".to_owned(),
            ));
        }
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                nodes.push(transform(i as f64 / nx as f64, j as f64 / ny as f64));
            }
        }
        let node_id = |i: usize, j: usize| j * (nx + 1) + i;
        let mut cells = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                cells.push(vec![
                    node_id(i, j),
                    node_id(i + 1, j),
                    node_id(i + 1, j + 1),
                    node_id(i, j + 1),
                ]);
            }
        }
        let mut boundary = Vec::new();
        for j in 0..ny {
            boundary.push((node_id(0, j), node_id(0, j + 1), 0)); // west
            boundary.push((node_id(nx, j + 1), node_id(nx, j), 1)); // east
        }
        for i in 0..nx {
            boundary.push((node_id(i + 1, 0), node_id(i, 0), 2)); // south
            boundary.push((node_id(i, ny), node_id(i + 1, ny), 3)); // north
        }
        Self::from_cells(nodes, cells, patches.to_vec(), &boundary)
    }

    /// Triangulated grid (each quad split into two Tri3 cells, alternating
    /// diagonal) over the unit square in parameter space.
    /// Patches are `[west, east, south, north]`.
    pub fn tri_grid<F>(nx: usize, ny: usize, patches: [Patch; 4], transform: F) -> CoreResult<Self>
    where
        F: Fn(f64, f64) -> [f64; 2],
    {
        if nx == 0 || ny == 0 {
            return Err(CoreError::Numerical(
                "grid dimensions must be > 0".to_owned(),
            ));
        }
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                nodes.push(transform(i as f64 / nx as f64, j as f64 / ny as f64));
            }
        }
        let node_id = |i: usize, j: usize| j * (nx + 1) + i;
        let mut cells = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let (sw, se, ne, nw) = (
                    node_id(i, j),
                    node_id(i + 1, j),
                    node_id(i + 1, j + 1),
                    node_id(i, j + 1),
                );
                if (i + j) % 2 == 0 {
                    cells.push(vec![sw, se, ne]);
                    cells.push(vec![sw, ne, nw]);
                } else {
                    cells.push(vec![sw, se, nw]);
                    cells.push(vec![se, ne, nw]);
                }
            }
        }
        let mut boundary = Vec::new();
        for j in 0..ny {
            boundary.push((node_id(0, j), node_id(0, j + 1), 0));
            boundary.push((node_id(nx, j + 1), node_id(nx, j), 1));
        }
        for i in 0..nx {
            boundary.push((node_id(i + 1, 0), node_id(i, 0), 2));
            boundary.push((node_id(i, ny), node_id(i + 1, ny), 3));
        }
        Self::from_cells(nodes, cells, patches.to_vec(), &boundary)
    }

    /// Number of cells.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of faces.
    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// Number of nodes.
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Node coordinates.
    pub fn nodes(&self) -> &[[f64; 2]] {
        &self.nodes
    }

    /// Cell node lists.
    pub fn cells(&self) -> &[Vec<usize>] {
        &self.cells
    }

    /// Cell centres.
    pub fn cell_centres(&self) -> &[[f64; 2]] {
        &self.cell_centres
    }

    /// Cell volumes (areas, unit depth).
    pub fn cell_volumes(&self) -> &[f64] {
        &self.cell_volumes
    }

    /// All faces.
    pub fn faces(&self) -> &[Face] {
        &self.faces
    }

    /// All patches.
    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// Face indices of a cell.
    pub fn cell_faces(&self, cell: usize) -> &[usize] {
        &self.cell_faces[cell]
    }

    /// Face-neighbour cells of a cell.
    pub fn cell_neighbours(&self, cell: usize) -> &[usize] {
        &self.cell_neighbours[cell]
    }

    /// Boundary face indices of a patch.
    pub fn patch_faces(&self, patch: usize) -> &[usize] {
        &self.patch_faces[patch]
    }

    /// Index of the patch with the given name, if present.
    pub fn patch_index(&self, name: &str) -> Option<usize> {
        self.patches.iter().position(|p| p.name == name)
    }

    /// Cell zones partitioning the mesh.
    pub fn cell_zones(&self) -> &[CellZone] {
        &self.cell_zones
    }

    /// Zone index per cell.
    pub fn cell_zone_of(&self) -> &[usize] {
        &self.cell_zone_of
    }

    /// Index of the cell zone with the given name, if present.
    pub fn zone_index(&self, name: &str) -> Option<usize> {
        self.cell_zones.iter().position(|z| z.name == name)
    }

    /// Total domain area.
    pub fn total_area(&self) -> f64 {
        self.cell_volumes.iter().sum()
    }

    /// Maximum non-orthogonality angle over all faces [degrees].
    pub fn max_non_orthogonality_deg(&self) -> f64 {
        self.faces
            .iter()
            .map(|f| f.non_orthogonality_deg)
            .fold(0.0, f64::max)
    }

    /// Maximum cell aspect ratio estimate: longest edge / shortest edge of
    /// the cell polygon, maximised over cells.
    pub fn max_aspect_ratio(&self) -> f64 {
        let mut worst = 1.0_f64;
        for cell in &self.cells {
            let m = cell.len();
            let mut lo = f64::INFINITY;
            let mut hi = 0.0_f64;
            for i in 0..m {
                let a = self.nodes[cell[i]];
                let b = self.nodes[cell[(i + 1) % m]];
                let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                lo = lo.min(len);
                hi = hi.max(len);
            }
            if lo > 0.0 {
                worst = worst.max(hi / lo);
            }
        }
        worst
    }

    /// Cell-type histogram: `(triangles, quads, other polygons)`.
    pub fn cell_type_counts(&self) -> (usize, usize, usize) {
        let mut tri = 0;
        let mut quad = 0;
        let mut other = 0;
        for cell in &self.cells {
            match cell.len() {
                3 => tri += 1,
                4 => quad += 1,
                _ => other += 1,
            }
        }
        (tri, quad, other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cavity_patches() -> [Patch; 4] {
        [
            Patch::new(
                "west",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "east",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "south",
                BoundaryCondition::Wall {
                    velocity: [0.0, 0.0],
                },
            ),
            Patch::new(
                "lid",
                BoundaryCondition::Wall {
                    velocity: [1.0, 0.0],
                },
            ),
        ]
    }

    #[test]
    fn quad_grid_geometry() -> CoreResult<()> {
        let mesh = UnstructuredMesh::quad_grid(4, 4, cavity_patches(), |x, y| [x, y])?;
        assert_eq!(mesh.n_cells(), 16);
        assert!((mesh.total_area() - 1.0).abs() < 1.0e-12);
        assert!(mesh.max_non_orthogonality_deg() < 1.0e-9);
        assert_eq!(mesh.cell_type_counts(), (0, 16, 0));
        // Closed domain: sum of boundary Sf = 0.
        let mut sum = [0.0, 0.0];
        for f in mesh.faces() {
            if f.neighbour.is_none() {
                sum[0] += f.sf[0];
                sum[1] += f.sf[1];
            }
        }
        assert!(sum[0].abs() < 1.0e-12 && sum[1].abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn skewed_grid_nonorthogonality() -> CoreResult<()> {
        // x' = x + 0.8 y gives side walls at atan(0.8) = 38.66 deg from vertical.
        let mesh = UnstructuredMesh::quad_grid(8, 8, cavity_patches(), |x, y| [x + 0.8 * y, y])?;
        let ang = mesh.max_non_orthogonality_deg();
        assert!((ang - 38.6598).abs() < 0.01, "angle {ang}");
        Ok(())
    }

    #[test]
    fn tri_grid_counts() -> CoreResult<()> {
        let mesh = UnstructuredMesh::tri_grid(4, 4, cavity_patches(), |x, y| [x, y])?;
        assert_eq!(mesh.cell_type_counts(), (32, 0, 0));
        assert!((mesh.total_area() - 1.0).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn rejects_clockwise_cells() {
        let nodes = vec![[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        let cells = vec![vec![0, 1, 2, 3]];
        let patches = vec![Patch::new(
            "wall",
            BoundaryCondition::Wall {
                velocity: [0.0, 0.0],
            },
        )];
        let boundary = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 0, 0)];
        assert!(UnstructuredMesh::from_cells(nodes, cells, patches, &boundary).is_err());
    }
}
