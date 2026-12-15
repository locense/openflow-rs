//! Gmsh `.msh` 4.1 (ASCII) mesh input.
//!
//! The parser reads `$MeshFormat`, `$PhysicalNames`, `$Entities`, `$Nodes`
//! and `$Elements`, maps physical curves to named boundary patches and
//! physical surfaces to cell zones, and builds a
//! [`cfd_core::UnstructuredMesh`] (the core stays zero-I/O; all file
//! handling lives here).
//!
//! Supported element types: 1 (Line2, boundary), 2 (Tri3), 3 (Quad4) and
//! 15 (Point1, ignored). Multi-region meshes (several 2D physical
//! surfaces, Phase 5 MRF) become co-node [`CellZone`]s partitioning the
//! single mesh; zone coverage/overlap is validated (structured errors).
//! Binary `.msh` files are rejected with a structured error asking for
//! ASCII output (`Mesh.Binary = 0`, the Gmsh default).

use std::collections::HashMap;
use std::path::Path;

use cfd_core::mesh::{BoundaryCondition, CellZone, Patch, UnstructuredMesh};
use cfd_core::{BoundaryKind, CaseDefinition};

use crate::error::{IoError, IoResult};

/// Mesh file formats recognised by openflow-rs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshFormat {
    /// Gmsh `.msh` (4.1).
    GmshMsh,
}

impl MeshFormat {
    /// Detect the mesh format from a path extension, if recognised.
    pub fn from_path(path: &Path) -> Option<Self> {
        match path.extension().and_then(|ext| ext.to_str()) {
            Some("msh") => Some(Self::GmshMsh),
            _ => None,
        }
    }
}

/// Result of importing a Gmsh mesh: the face-based mesh plus zone and
/// physical-name metadata needed by inspection / MRF.
#[derive(Debug, Clone)]
pub struct GmshImport {
    /// Face-based unstructured mesh with named patches.
    pub mesh: UnstructuredMesh,
    /// Cell zones from 2D physical surfaces (full coverage, no overlap:
    /// every cell belongs to exactly one zone).
    pub cell_zones: Vec<CellZone>,
    /// Zone index per cell (index into [`GmshImport::cell_zones`]).
    pub cell_zone_of: Vec<usize>,
    /// All physical names as `(dimension, tag, name)`.
    pub physical_names: Vec<(i64, i64, String)>,
}

fn parse_err(line: usize, message: impl Into<String>) -> IoError {
    IoError::GmshParse {
        line,
        message: message.into(),
    }
}

/// Line cursor over the `.msh` text with 1-based line numbers.
struct Lines<'a> {
    iter: std::iter::Enumerate<std::str::Lines<'a>>,
    peeked: Option<(usize, &'a str)>,
}

impl<'a> Lines<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            iter: text.lines().enumerate(),
            peeked: None,
        }
    }

    fn next_nonempty(&mut self) -> Option<(usize, &'a str)> {
        if let Some(item) = self.peeked.take() {
            return Some(item);
        }
        for (i, line) in self.iter.by_ref() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                return Some((i + 1, trimmed));
            }
        }
        None
    }

    fn peek_nonempty(&mut self) -> Option<(usize, &'a str)> {
        if self.peeked.is_none() {
            self.peeked = self.next_nonempty();
        }
        self.peeked
    }
}

fn parse_i64s(line_no: usize, line: &str, what: &str) -> IoResult<Vec<i64>> {
    line.split_whitespace()
        .map(|tok| {
            tok.parse::<i64>()
                .map_err(|_| parse_err(line_no, format!("expected integer in {what}, got `{tok}`")))
        })
        .collect()
}

fn parse_f64s(line_no: usize, line: &str, what: &str) -> IoResult<Vec<f64>> {
    line.split_whitespace()
        .map(|tok| {
            tok.parse::<f64>()
                .map_err(|_| parse_err(line_no, format!("expected number in {what}, got `{tok}`")))
        })
        .collect()
}

fn expect<'a>(lines: &mut Lines<'a>, section: &str) -> IoResult<(usize, &'a str)> {
    lines
        .next_nonempty()
        .ok_or_else(|| parse_err(0, format!("unexpected end of file inside {section}")))
}

/// Entity metadata: physical tags per (dimension, entity tag).
#[derive(Default)]
struct Entities {
    physical: HashMap<(i64, i64), Vec<i64>>,
}

/// Parse Gmsh `.msh` 4.1 ASCII text, assigning boundary conditions through
/// `bc_for_patch` (called once per physical-curve patch name).
pub fn parse_gmsh_msh_str(
    text: &str,
    bc_for_patch: &dyn Fn(&str) -> BoundaryCondition,
) -> IoResult<GmshImport> {
    let mut lines = Lines::new(text);
    let mut physical_names: Vec<(i64, i64, String)> = Vec::new();
    let mut entities = Entities::default();
    // node tag -> coordinates
    let mut node_coords: HashMap<i64, [f64; 2]> = HashMap::new();
    // (entity dim, entity tag, element type, node tags)
    let mut elements: Vec<(i64, i64, i64, Vec<i64>)> = Vec::new();
    let mut saw_format = false;
    let mut saw_nodes = false;
    let mut saw_elements = false;

    while let Some((line_no, line)) = lines.next_nonempty() {
        match line {
            "$MeshFormat" => {
                let (ln, content) = expect(&mut lines, "$MeshFormat")?;
                let parts: Vec<&str> = content.split_whitespace().collect();
                if parts.len() < 2 {
                    return Err(parse_err(ln, "malformed $MeshFormat line"));
                }
                if !parts[0].starts_with("4.") {
                    return Err(parse_err(
                        ln,
                        format!(
                            "unsupported Gmsh format version `{}`; expected 4.1 ASCII",
                            parts[0]
                        ),
                    ));
                }
                if parts[1] != "0" {
                    return Err(parse_err(
                        ln,
                        "binary .msh is not supported; write ASCII (Mesh.Binary = 0)",
                    ));
                }
                saw_format = true;
                skip_to_end(&mut lines, "$EndMeshFormat")?;
            }
            "$PhysicalNames" => {
                let (ln, content) = expect(&mut lines, "$PhysicalNames")?;
                let count = parse_i64s(ln, content, "$PhysicalNames count")?;
                let n = *count
                    .first()
                    .ok_or_else(|| parse_err(ln, "$PhysicalNames count missing"))?;
                for _ in 0..n {
                    let (ln, entry) = expect(&mut lines, "$PhysicalNames")?;
                    // `dim tag "name"` — the name may contain spaces.
                    let mut split = entry.splitn(3, char::is_whitespace);
                    let dim = split
                        .next()
                        .and_then(|s| s.parse::<i64>().ok())
                        .ok_or_else(|| parse_err(ln, "malformed $PhysicalNames entry"))?;
                    let tag = split
                        .next()
                        .and_then(|s| s.trim().parse::<i64>().ok())
                        .ok_or_else(|| parse_err(ln, "malformed $PhysicalNames entry"))?;
                    let name = split
                        .next()
                        .map(|s| s.trim().trim_matches('"').to_owned())
                        .ok_or_else(|| parse_err(ln, "physical name missing"))?;
                    if name.is_empty() {
                        return Err(parse_err(ln, "physical name must not be empty"));
                    }
                    physical_names.push((dim, tag, name));
                }
                skip_to_end(&mut lines, "$EndPhysicalNames")?;
            }
            "$Entities" => {
                let (ln, content) = expect(&mut lines, "$Entities")?;
                let counts = parse_i64s(ln, content, "$Entities header")?;
                if counts.len() < 4 {
                    return Err(parse_err(ln, "$Entities header needs 4 counts"));
                }
                let (n_points, n_curves, n_surfaces, n_volumes) =
                    (counts[0], counts[1], counts[2], counts[3]);
                if n_volumes > 0 {
                    return Err(parse_err(
                        ln,
                        "3D volume entities are not supported by this 2D solver",
                    ));
                }
                // Points: tag x y z numPhysicalTags [tags...]
                for _ in 0..n_points {
                    let (ln, entry) = expect(&mut lines, "$Entities points")?;
                    let toks: Vec<&str> = entry.split_whitespace().collect();
                    if toks.len() < 5 {
                        return Err(parse_err(ln, "malformed $Entities point"));
                    }
                    let tag = parse_token_i64(ln, toks[0])?;
                    let n_phys = parse_token_i64(ln, toks[4])? as usize;
                    let phys = parse_physical_tags(ln, &toks, 5, n_phys)?;
                    entities.physical.insert((0, tag), phys);
                }
                // Curves/surfaces: tag bbox(6) numPhysicalTags [tags...]
                // numBounding [signed tags...]
                for (dim, count) in [(1_i64, n_curves), (2_i64, n_surfaces)] {
                    for _ in 0..count {
                        let (ln, entry) = expect(&mut lines, "$Entities")?;
                        let toks: Vec<&str> = entry.split_whitespace().collect();
                        if toks.len() < 8 {
                            return Err(parse_err(ln, "malformed $Entities curve/surface"));
                        }
                        let tag = parse_token_i64(ln, toks[0])?;
                        let n_phys = parse_token_i64(ln, toks[7])? as usize;
                        let phys = parse_physical_tags(ln, &toks, 8, n_phys)?;
                        entities.physical.insert((dim, tag), phys);
                    }
                }
                skip_to_end(&mut lines, "$EndEntities")?;
            }
            "$Nodes" => {
                let (ln, content) = expect(&mut lines, "$Nodes")?;
                let header = parse_i64s(ln, content, "$Nodes header")?;
                if header.len() < 2 {
                    return Err(parse_err(ln, "$Nodes header needs block/node counts"));
                }
                let n_blocks = header[0];
                for _ in 0..n_blocks {
                    let (ln, block) = expect(&mut lines, "$Nodes block")?;
                    let bh = parse_i64s(ln, block, "$Nodes block header")?;
                    if bh.len() < 4 {
                        return Err(parse_err(ln, "$Nodes block header needs 4 values"));
                    }
                    let (parametric, count) = (bh[2], bh[3]);
                    if parametric != 0 {
                        return Err(parse_err(
                            ln,
                            "parametric node coordinates are not supported; \
                             write with Mesh.SaveAll / non-parametric output",
                        ));
                    }
                    let mut tags = Vec::with_capacity(count.max(0) as usize);
                    for _ in 0..count {
                        let (ln, tag_line) = expect(&mut lines, "$Nodes tags")?;
                        let vals = parse_i64s(ln, tag_line, "node tag")?;
                        let tag = *vals
                            .first()
                            .ok_or_else(|| parse_err(ln, "node tag missing"))?;
                        tags.push(tag);
                    }
                    for tag in tags {
                        let (ln, coord_line) = expect(&mut lines, "$Nodes coordinates")?;
                        let coords = parse_f64s(ln, coord_line, "node coordinates")?;
                        if coords.len() < 2 {
                            return Err(parse_err(ln, "node needs at least x y coordinates"));
                        }
                        if node_coords.insert(tag, [coords[0], coords[1]]).is_some() {
                            return Err(parse_err(ln, format!("duplicate node tag {tag}")));
                        }
                    }
                }
                saw_nodes = true;
                skip_to_end(&mut lines, "$EndNodes")?;
            }
            "$Elements" => {
                let (ln, content) = expect(&mut lines, "$Elements")?;
                let header = parse_i64s(ln, content, "$Elements header")?;
                let n_blocks = *header
                    .first()
                    .ok_or_else(|| parse_err(ln, "$Elements header missing"))?;
                for _ in 0..n_blocks {
                    let (ln, block) = expect(&mut lines, "$Elements block")?;
                    let bh = parse_i64s(ln, block, "$Elements block header")?;
                    if bh.len() < 4 {
                        return Err(parse_err(ln, "$Elements block header needs 4 values"));
                    }
                    let (dim, entity, elem_type, count) = (bh[0], bh[1], bh[2], bh[3]);
                    let nodes_per = match elem_type {
                        15 => 1, // Point1
                        1 => 2,  // Line2
                        2 => 3,  // Tri3
                        3 => 4,  // Quad4
                        other => {
                            return Err(IoError::UnsupportedElement {
                                element_type: other,
                                detail: format!("entity dim {dim} tag {entity}"),
                            })
                        }
                    };
                    for _ in 0..count {
                        let (ln, elem_line) = expect(&mut lines, "$Elements")?;
                        let vals = parse_i64s(ln, elem_line, "element connectivity")?;
                        if vals.len() < 1 + nodes_per {
                            return Err(parse_err(
                                ln,
                                format!("element type {elem_type} needs {nodes_per} node tags"),
                            ));
                        }
                        elements.push((dim, entity, elem_type, vals[1..=nodes_per].to_vec()));
                    }
                }
                saw_elements = true;
                skip_to_end(&mut lines, "$EndElements")?;
            }
            other if other.starts_with('$') && !other.starts_with("$End") => {
                // Unknown section: skip to its $End marker if present.
                let end = format!("$End{}", &other[1..]);
                skip_unknown_section(&mut lines, &end);
            }
            other => {
                return Err(parse_err(
                    line_no,
                    format!("unexpected content outside a section: `{other}`"),
                ));
            }
        }
    }

    if !saw_format {
        return Err(parse_err(0, "missing $MeshFormat section"));
    }
    if !saw_nodes || node_coords.is_empty() {
        return Err(parse_err(0, "missing or empty $Nodes section"));
    }
    if !saw_elements || elements.is_empty() {
        return Err(parse_err(0, "missing or empty $Elements section"));
    }

    build_import(
        &physical_names,
        &entities,
        &node_coords,
        &elements,
        bc_for_patch,
    )
}

fn parse_token_i64(line_no: usize, tok: &str) -> IoResult<i64> {
    tok.parse::<i64>()
        .map_err(|_| parse_err(line_no, format!("expected integer, got `{tok}`")))
}

fn parse_physical_tags(
    line_no: usize,
    toks: &[&str],
    start: usize,
    count: usize,
) -> IoResult<Vec<i64>> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let tok = toks
            .get(start + i)
            .ok_or_else(|| parse_err(line_no, "entity lists fewer physical tags than declared"))?;
        out.push(parse_token_i64(line_no, tok)?);
    }
    Ok(out)
}

fn skip_to_end(lines: &mut Lines<'_>, end_marker: &str) -> IoResult<()> {
    match lines.next_nonempty() {
        Some((_, line)) if line == end_marker => Ok(()),
        Some((ln, line)) => Err(parse_err(
            ln,
            format!("expected {end_marker}, got `{line}`"),
        )),
        None => Err(parse_err(0, format!("missing {end_marker}"))),
    }
}

fn skip_unknown_section(lines: &mut Lines<'_>, end_marker: &str) {
    while let Some((_, line)) = lines.peek_nonempty() {
        if line == end_marker {
            let _ = lines.next_nonempty();
            return;
        }
        if line.starts_with('$') {
            return; // next section starts; leave it for the main loop
        }
        let _ = lines.next_nonempty();
    }
}

fn physical_name(physical_names: &[(i64, i64, String)], dim: i64, tag: i64) -> Option<&str> {
    physical_names
        .iter()
        .find(|(d, t, _)| *d == dim && *t == tag)
        .map(|(_, _, name)| name.as_str())
}

fn build_import(
    physical_names: &[(i64, i64, String)],
    entities: &Entities,
    node_coords: &HashMap<i64, [f64; 2]>,
    elements: &[(i64, i64, i64, Vec<i64>)],
    bc_for_patch: &dyn Fn(&str) -> BoundaryCondition,
) -> IoResult<GmshImport> {
    // Collect cells (dim 2) and boundary lines (dim 1).
    let mut raw_cells: Vec<Vec<i64>> = Vec::new();
    let mut raw_cell_zone_names: Vec<String> = Vec::new();
    let mut raw_boundary: Vec<(i64, i64, String)> = Vec::new();
    // Line elements on curves without a physical name: internal block
    // interfaces in multi-block meshes (skipped), unless they turn out to
    // lie on the domain boundary (error below).
    let mut raw_unnamed_lines: Vec<(i64, i64, i64)> = Vec::new();
    let has_physical_surfaces = physical_names.iter().any(|(dim, _, _)| *dim == 2);
    for (dim, entity, elem_type, nodes) in elements {
        match (dim, elem_type) {
            (2, 2) | (2, 3) => {
                let names = entity_physical_names(physical_names, entities, 2, *entity);
                if names.len() > 1 {
                    return Err(parse_err(
                        0,
                        format!(
                            "surface entity {entity} belongs to {} physical surfaces                              ({}); cell zones must not overlap",
                            names.len(),
                            names.join(", ")
                        ),
                    ));
                }
                let zone = match names.into_iter().next() {
                    Some(name) => name,
                    None if has_physical_surfaces => {
                        return Err(parse_err(
                            0,
                            format!(
                                "surface entity {entity} has no physical surface;                                  cell zones must cover every cell (add a Physical                                  Surface group in Gmsh)"
                            ),
                        ));
                    }
                    // Legacy single-region mesh without physical surfaces.
                    None => "fluid".to_owned(),
                };
                raw_cells.push(nodes.clone());
                raw_cell_zone_names.push(zone);
            }
            (1, 1) => match entity_physical_name(physical_names, entities, 1, *entity) {
                Some(patch) => raw_boundary.push((nodes[0], nodes[1], patch)),
                None => raw_unnamed_lines.push((nodes[0], nodes[1], *entity)),
            },
            (0, 15) => {} // point elements carry no geometry for the solver
            _ => {
                return Err(parse_err(
                    0,
                    format!(
                        "element type {elem_type} on entity dim {dim} is inconsistent \
                         (expected Line2 on curves, Tri3/Quad4 on surfaces)"
                    ),
                ))
            }
        }
    }
    if raw_cells.is_empty() {
        return Err(parse_err(
            0,
            "mesh contains no 2D cells (Tri3/Quad4 surface elements)",
        ));
    }
    {
        // Overlapping zones would duplicate cells (same node set in two
        // physical surfaces); reject instead of silently double-counting.
        let mut seen_cells: std::collections::HashSet<Vec<i64>> = std::collections::HashSet::new();
        for (ci, cell) in raw_cells.iter().enumerate() {
            let mut key = cell.clone();
            key.sort_unstable();
            if !seen_cells.insert(key) {
                return Err(parse_err(
                    0,
                    format!(
                        "cell {ci} (zone `{}`) duplicates another cell;                          cell zones must not overlap",
                        raw_cell_zone_names[ci]
                    ),
                ));
            }
        }
    }
    if raw_boundary.is_empty() {
        return Err(parse_err(
            0,
            "mesh contains no boundary Line2 elements with physical names",
        ));
    }

    // Unnamed lines on the domain boundary cannot be assigned a boundary
    // condition; unnamed internal interfaces are simply skipped.
    if !raw_unnamed_lines.is_empty() {
        let mut edge_count: HashMap<(i64, i64), usize> = HashMap::new();
        for cell in &raw_cells {
            for i in 0..cell.len() {
                let (a, b) = (cell[i], cell[(i + 1) % cell.len()]);
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_count.entry(key).or_insert(0) += 1;
            }
        }
        for (a, b, entity) in &raw_unnamed_lines {
            let key = if a < b { (*a, *b) } else { (*b, *a) };
            if edge_count.get(&key) == Some(&1) {
                return Err(parse_err(
                    0,
                    format!(
                        "boundary curve entity {entity} has no physical name; \
                         add a Physical Curve group in Gmsh so the patch can \
                         be assigned a boundary condition"
                    ),
                ));
            }
        }
    }

    // Prune unused nodes and remap tags to dense indices (sorted by tag
    // for determinism).
    let mut used: Vec<i64> = Vec::new();
    let mut seen: HashMap<i64, ()> = HashMap::new();
    for cell in &raw_cells {
        for &tag in cell {
            if seen.insert(tag, ()).is_none() {
                used.push(tag);
            }
        }
    }
    used.sort_unstable();
    let mut index_of: HashMap<i64, usize> = HashMap::with_capacity(used.len());
    let mut nodes: Vec<[f64; 2]> = Vec::with_capacity(used.len());
    for tag in &used {
        let coord = node_coords
            .get(tag)
            .ok_or_else(|| parse_err(0, format!("element references missing node tag {tag}")))?;
        index_of.insert(*tag, nodes.len());
        nodes.push(*coord);
    }
    let remap = |tag: i64| -> IoResult<usize> {
        index_of
            .get(&tag)
            .copied()
            .ok_or_else(|| parse_err(0, format!("boundary references missing node tag {tag}")))
    };

    // Cells, forced counter-clockwise.
    let mut cells: Vec<Vec<usize>> = Vec::with_capacity(raw_cells.len());
    for raw in &raw_cells {
        let mut cell: Vec<usize> = raw.iter().map(|&t| remap(t)).collect::<IoResult<_>>()?;
        let mut twice_area = 0.0;
        for i in 0..cell.len() {
            let a = nodes[cell[i]];
            let b = nodes[cell[(i + 1) % cell.len()]];
            twice_area += a[0] * b[1] - b[0] * a[1];
        }
        if twice_area < 0.0 {
            cell.reverse();
        } else if twice_area == 0.0 {
            return Err(parse_err(0, "degenerate zero-area cell in mesh"));
        }
        cells.push(cell);
    }

    // Patches in first-appearance order.
    let mut patch_names: Vec<String> = Vec::new();
    for (_, _, name) in &raw_boundary {
        if !patch_names.contains(name) {
            patch_names.push(name.clone());
        }
    }
    let patches: Vec<Patch> = patch_names
        .iter()
        .map(|name| Patch::new(name.clone(), bc_for_patch(name)))
        .collect();
    let mut boundary_faces: Vec<(usize, usize, usize)> = Vec::with_capacity(raw_boundary.len());
    for (a, b, name) in &raw_boundary {
        let patch = patch_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| parse_err(0, format!("unknown patch `{name}`")))?;
        boundary_faces.push((remap(*a)?, remap(*b)?, patch));
    }

    // Cell zones in first-appearance order; the core constructor
    // validates the partition (full coverage, unique names, no empty zone).
    let mut zone_names: Vec<String> = Vec::new();
    let mut cell_zone_of: Vec<usize> = Vec::with_capacity(raw_cell_zone_names.len());
    for name in &raw_cell_zone_names {
        let zone = match zone_names.iter().position(|z| z == name) {
            Some(z) => z,
            None => {
                zone_names.push(name.clone());
                zone_names.len() - 1
            }
        };
        cell_zone_of.push(zone);
    }
    let mesh = UnstructuredMesh::from_cells_with_zones(
        nodes,
        cells,
        patches,
        &boundary_faces,
        zone_names,
        cell_zone_of.clone(),
    )?;
    let cell_zones: Vec<CellZone> = mesh.cell_zones().to_vec();

    Ok(GmshImport {
        mesh,
        cell_zones,
        cell_zone_of,
        physical_names: physical_names.to_vec(),
    })
}

fn entity_physical_name(
    physical_names: &[(i64, i64, String)],
    entities: &Entities,
    dim: i64,
    entity: i64,
) -> Option<String> {
    entity_physical_names(physical_names, entities, dim, entity)
        .into_iter()
        .next()
}

/// All distinct physical names of an entity (more than one on a surface
/// means overlapping cell zones).
fn entity_physical_names(
    physical_names: &[(i64, i64, String)],
    entities: &Entities,
    dim: i64,
    entity: i64,
) -> Vec<String> {
    let Some(tags) = entities.physical.get(&(dim, entity)) else {
        return Vec::new();
    };
    let mut names: Vec<String> = Vec::new();
    for &tag in tags {
        if let Some(name) = physical_name(physical_names, dim, tag) {
            if !names.iter().any(|n| n == name) {
                names.push(name.to_owned());
            }
        }
    }
    names
}

/// Boundary condition for a patch under a case definition: explicit
/// `boundaries` assignment first, otherwise name inference
/// (`inlet*` -> velocity inlet with the case inlet velocity, `outlet*` ->
/// pressure outlet at 0, `symmetry*`/`sym*` -> symmetry, else no-slip
/// wall). Matching is case-insensitive.
pub fn boundary_condition_for(case: &CaseDefinition, patch_name: &str) -> BoundaryCondition {
    // MRF rotating wall patches rotate rigidly with the zone.
    if let Some(mrf) = &case.mrf {
        if mrf.rotating_wall_patches.iter().any(|n| n == patch_name) {
            return BoundaryCondition::RotatingWall {
                centre: mrf.centre,
                omega: mrf.omega,
            };
        }
    }
    if let Some(b) = case.boundary(patch_name) {
        return match b.kind {
            BoundaryKind::Wall => BoundaryCondition::Wall {
                velocity: b.velocity,
            },
            BoundaryKind::Inlet => BoundaryCondition::Inlet {
                velocity: b.velocity,
            },
            BoundaryKind::PressureOutlet => BoundaryCondition::PressureOutlet {
                pressure: b.pressure,
            },
            BoundaryKind::Symmetry => BoundaryCondition::Symmetry,
            BoundaryKind::RotatingWall => BoundaryCondition::RotatingWall {
                centre: b.centre,
                omega: b.omega,
            },
        };
    }
    let lower = patch_name.to_ascii_lowercase();
    if lower.starts_with("inlet") {
        BoundaryCondition::Inlet {
            velocity: case.inlet_velocity,
        }
    } else if lower.starts_with("outlet") {
        BoundaryCondition::PressureOutlet { pressure: 0.0 }
    } else if lower.starts_with("symmetry") || lower.starts_with("sym") {
        BoundaryCondition::Symmetry
    } else {
        BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        }
    }
}

/// Read a Gmsh `.msh` 4.1 ASCII file, assigning boundary conditions from
/// the case definition (explicit assignments + name inference).
pub fn read_gmsh_msh(path: &Path, case: &CaseDefinition) -> IoResult<GmshImport> {
    let text = std::fs::read_to_string(path).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })?;
    parse_gmsh_msh_str(&text, &|name| boundary_condition_for(case, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    /// Minimal real Gmsh 4.1 file: unit square, 2 Tri3 cells, 4 named
    /// boundary curves, one physical surface. Node tags are deliberately
    /// non-dense and one cell is clockwise to exercise remapping and
    /// orientation fixing.
    const TINY_MSH: &str = "\
$MeshFormat
4.1 0 8
$EndMeshFormat
$PhysicalNames
5
1 1 \"inlet\"
1 2 \"outlet\"
1 3 \"top wall\"
1 4 \"bottom\"
2 5 \"fluid\"
$EndPhysicalNames
$Entities
4 4 1 0
1 0 0 0 0
2 1 0 0 0
3 1 1 0 0
4 0 1 0 0
1 0 0 0 0 1 0 1 1 2 1 -4
2 1 0 0 1 1 0 1 2 2 2 -3
3 0 1 0 1 1 0 1 3 2 3 -2
4 0 0 0 0 1 0 1 4 2 4 -1
1 0 0 0 1 1 0 1 5 4 1 2 3 4
$EndEntities
$Nodes
1 4 10 40
2 1 0 4
10
20
30
40
0 0 0
1 0 0
1 1 0
0 1 0
$EndNodes
$Elements
5 6 1 6
1 1 1 1
1 40 10
1 2 1 1
2 20 30
1 3 1 1
3 30 40
1 4 1 1
4 10 20
2 1 2 2
5 10 20 30
6 10 40 30
$EndElements
";

    fn wall_bc(_name: &str) -> BoundaryCondition {
        BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        }
    }

    #[test]
    fn parses_tiny_gmsh_with_physical_names_and_zones() -> TestResult {
        let case = CaseDefinition::default();
        let import = parse_gmsh_msh_str(TINY_MSH, &|name| boundary_condition_for(&case, name))?;
        let mesh = &import.mesh;
        assert_eq!(mesh.n_cells(), 2);
        assert_eq!(mesh.n_nodes(), 4);
        assert_eq!(mesh.cell_type_counts(), (2, 0, 0));
        assert!((mesh.total_area() - 1.0).abs() < 1.0e-12);
        let names: Vec<&str> = mesh.patches().iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["inlet", "outlet", "top wall", "bottom"]);
        assert!(matches!(
            mesh.patches()[0].bc,
            BoundaryCondition::Inlet { .. }
        ));
        assert!(matches!(
            mesh.patches()[1].bc,
            BoundaryCondition::PressureOutlet { .. }
        ));
        assert_eq!(import.cell_zones.len(), 1);
        assert_eq!(import.cell_zones[0].name, "fluid");
        assert_eq!(import.cell_zones[0].cells.len(), 2);
        assert_eq!(import.cell_zone_of, [0, 0]);
        Ok(())
    }

    #[test]
    fn explicit_case_boundary_overrides_name_inference() -> TestResult {
        let mut case = CaseDefinition::default();
        case.boundaries.push(cfd_core::BoundaryPatchDefinition {
            name: "inlet".to_owned(),
            kind: BoundaryKind::Symmetry,
            ..Default::default()
        });
        let import = parse_gmsh_msh_str(TINY_MSH, &|name| boundary_condition_for(&case, name))?;
        assert!(matches!(
            import.mesh.patches()[0].bc,
            BoundaryCondition::Symmetry
        ));
        Ok(())
    }

    #[test]
    fn rejects_binary_and_wrong_version() {
        let binary = TINY_MSH.replace("4.1 0 8", "4.1 1 8");
        assert!(matches!(
            parse_gmsh_msh_str(&binary, &wall_bc),
            Err(IoError::GmshParse { .. })
        ));
        let old = TINY_MSH.replace("4.1 0 8", "2.2 0 8");
        assert!(matches!(
            parse_gmsh_msh_str(&old, &wall_bc),
            Err(IoError::GmshParse { .. })
        ));
    }

    #[test]
    fn rejects_unsupported_element_type() {
        // Turn the Tri3 block into a Tet4 (type 4) block header.
        let tet = TINY_MSH.replace("2 1 2 2", "2 1 4 2");
        assert!(matches!(
            parse_gmsh_msh_str(&tet, &wall_bc),
            Err(IoError::UnsupportedElement {
                element_type: 4,
                ..
            })
        ));
    }

    #[test]
    fn rejects_missing_node_reference_and_garbage() {
        let missing = TINY_MSH.replace("5 10 20 30", "5 10 20 99");
        assert!(parse_gmsh_msh_str(&missing, &wall_bc).is_err());
        assert!(parse_gmsh_msh_str("not a mesh", &wall_bc).is_err());
        assert!(parse_gmsh_msh_str("", &wall_bc).is_err());
    }

    #[test]
    fn parses_two_cell_zones_and_rejects_overlap_and_uncovered() -> TestResult {
        let case = CaseDefinition::default();
        // Two surface entities / two physical surfaces: one cell each.
        let two_zones = TINY_MSH
            .replace("$PhysicalNames\n5\n", "$PhysicalNames\n6\n")
            .replace("2 5 \"fluid\"\n", "2 5 \"stator\"\n2 6 \"rotor\"\n")
            .replace("$Entities\n4 4 1 0\n", "$Entities\n4 4 2 0\n")
            .replace(
                "1 0 0 0 1 1 0 1 5 4 1 2 3 4\n",
                "1 0 0 0 1 1 0 1 5 4 1 2 3 4\n2 0 0 0 1 1 0 1 6 4 1 2 3 4\n",
            )
            .replace("$Elements\n5 6 1 6\n", "$Elements\n6 6 1 6\n")
            .replace(
                "2 1 2 2\n5 10 20 30\n6 10 40 30\n",
                "2 1 2 1\n5 10 20 30\n2 2 2 1\n6 10 40 30\n",
            );
        let import = parse_gmsh_msh_str(&two_zones, &|name| boundary_condition_for(&case, name))?;
        assert_eq!(import.cell_zones.len(), 2);
        assert_eq!(import.cell_zones[0].name, "stator");
        assert_eq!(import.cell_zones[1].name, "rotor");
        assert_eq!(import.cell_zone_of, [0, 1]);
        assert_eq!(import.mesh.cell_zones().len(), 2);

        // Overlapping zones: one surface entity in two physical surfaces.
        let overlap = TINY_MSH
            .replace("$PhysicalNames\n5\n", "$PhysicalNames\n6\n")
            .replace("2 5 \"fluid\"\n", "2 5 \"fluid\"\n2 6 \"rotor\"\n")
            .replace(
                "1 0 0 0 1 1 0 1 5 4 1 2 3 4\n",
                "1 0 0 0 1 1 0 2 5 6 4 1 2 3 4\n",
            );
        let err = parse_gmsh_msh_str(&overlap, &wall_bc);
        assert!(matches!(err, Err(IoError::GmshParse { .. })), "{err:?}");

        // Uncovered: physical surfaces exist but the entity has none.
        let uncovered = TINY_MSH.replace(
            "1 0 0 0 1 1 0 1 5 4 1 2 3 4\n",
            "1 0 0 0 1 1 0 0 4 1 2 3 4\n",
        );
        assert!(parse_gmsh_msh_str(&uncovered, &wall_bc).is_err());

        // Duplicated cell (same node set twice) = overlapping zones.
        let duplicate = TINY_MSH.replace("6 10 40 30", "6 10 20 30");
        assert!(parse_gmsh_msh_str(&duplicate, &wall_bc).is_err());

        // Legacy single-region mesh without any physical surface.
        let legacy = TINY_MSH
            .replace("$PhysicalNames\n5\n", "$PhysicalNames\n4\n")
            .replace("2 5 \"fluid\"\n", "")
            .replace(
                "1 0 0 0 1 1 0 1 5 4 1 2 3 4\n",
                "1 0 0 0 1 1 0 0 4 1 2 3 4\n",
            );
        let import = parse_gmsh_msh_str(&legacy, &wall_bc)?;
        assert_eq!(import.cell_zones.len(), 1);
        assert_eq!(import.cell_zones[0].name, "fluid");
        assert_eq!(import.cell_zones[0].cells.len(), 2);
        Ok(())
    }

    #[test]
    fn mrf_rotating_wall_patch_becomes_rotating_wall_bc() {
        let case = CaseDefinition {
            mrf: Some(cfd_core::MrfSettings {
                zone_name: "rotor".to_owned(),
                omega: 2.0,
                centre: [0.0, 0.0],
                rotating_wall_patches: vec!["blades".to_owned()],
            }),
            ..CaseDefinition::default()
        };
        assert!(matches!(
            boundary_condition_for(&case, "blades"),
            BoundaryCondition::RotatingWall { omega, .. } if omega == 2.0
        ));
    }

    #[test]
    fn detects_gmsh_extension() {
        assert_eq!(
            MeshFormat::from_path(Path::new("cylinder.msh")),
            Some(MeshFormat::GmshMsh)
        );
        assert_eq!(MeshFormat::from_path(Path::new("cylinder.vtu")), None);
    }
}
