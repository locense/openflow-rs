//! VTK/VTU field output and ParaView `.pvd` time-series export.
//!
//! Steady VTU writing (ASCII XML unstructured grid, readable by
//! ParaView): points, Tri3/Quad4 connectivity, and cell data `u`, `v`,
//! `p` plus the `velocity` vector. Phase 4 adds the `.pvd` collection
//! referencing transient `step_XXXX.vtu` snapshots with their timesteps.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use cfd_core::mesh::UnstructuredMesh;

use crate::error::{IoError, IoResult};

/// Canonical transient snapshot file name, e.g. `step_0042.vtu`.
pub fn snapshot_file_name(step: u64) -> PathBuf {
    PathBuf::from(format!("step_{step:04}.vtu"))
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn check_len(name: &str, values: &[f64], expected: usize) -> IoResult<()> {
    if values.len() == expected {
        Ok(())
    } else {
        Err(IoError::FieldMismatch(format!(
            "field `{name}` has {} values, mesh has {expected} cells",
            values.len()
        )))
    }
}

/// Render a steady field as VTU (ASCII XML) text.
///
/// Cell data: scalars `u`, `v`, `p` and vector `velocity` (z = 0).
/// VTK cell types: 5 (triangle), 9 (quad).
pub fn render_vtu(mesh: &UnstructuredMesh, u: &[f64], v: &[f64], p: &[f64]) -> IoResult<String> {
    render_vtu_with_fields(mesh, u, v, p, &[])
}

/// Like [`render_vtu`], with extra named cell-data scalar fields
/// (Phase 9 turbulence: `k`, `omega`, `nut`).
pub fn render_vtu_with_fields(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    extra_fields: &[(&str, &[f64])],
) -> IoResult<String> {
    let n_cells = mesh.n_cells();
    check_len("u", u, n_cells)?;
    check_len("v", v, n_cells)?;
    check_len("p", p, n_cells)?;
    for (name, values) in [("u", u), ("v", v), ("p", p)] {
        if values.iter().any(|x| !x.is_finite()) {
            return Err(IoError::FieldMismatch(format!(
                "field `{name}` contains non-finite values"
            )));
        }
    }
    for (name, values) in extra_fields {
        check_len(name, values, n_cells)?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(IoError::FieldMismatch(format!(
                "field `{name}` contains non-finite values"
            )));
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n\
         <UnstructuredGrid>\n\
         <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">",
        mesh.n_nodes(),
        n_cells
    );

    // Points.
    out.push_str(
        "<Points>\n<DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    for node in mesh.nodes() {
        let _ = writeln!(out, "{:.17e} {:.17e} 0", node[0], node[1]);
    }
    out.push_str("</DataArray>\n</Points>\n");

    // Cells: connectivity / offsets / types.
    out.push_str("<Cells>\n<DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n");
    for cell in mesh.cells() {
        for (i, node) in cell.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{node}");
        }
        out.push('\n');
    }
    out.push_str("</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n");
    let mut offset = 0_usize;
    for cell in mesh.cells() {
        offset += cell.len();
        let _ = writeln!(out, "{offset}");
    }
    out.push_str("</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
    for cell in mesh.cells() {
        let vtk_type = match cell.len() {
            3 => 5,
            4 => 9,
            other => {
                return Err(IoError::FieldMismatch(format!(
                    "cell with {other} nodes has no VTU type mapping (Tri3/Quad4 only)"
                )))
            }
        };
        let _ = writeln!(out, "{vtk_type}");
    }
    out.push_str("</DataArray>\n</Cells>\n");

    // Cell data.
    out.push_str("<CellData Scalars=\"p\" Vectors=\"velocity\">\n");
    for (name, values) in [("u", u), ("v", v), ("p", p)] {
        let _ = writeln!(
            out,
            "<DataArray type=\"Float64\" Name=\"{}\" format=\"ascii\">",
            xml_escape(name)
        );
        for value in values {
            let _ = writeln!(out, "{value:.17e}");
        }
        out.push_str("</DataArray>\n");
    }
    for (name, values) in extra_fields {
        let _ = writeln!(
            out,
            "<DataArray type=\"Float64\" Name=\"{}\" format=\"ascii\">",
            xml_escape(name)
        );
        for value in *values {
            let _ = writeln!(out, "{value:.17e}");
        }
        out.push_str("</DataArray>\n");
    }
    out.push_str(
        "<DataArray type=\"Float64\" Name=\"velocity\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    for i in 0..n_cells {
        let _ = writeln!(out, "{:.17e} {:.17e} 0", u[i], v[i]);
    }
    out.push_str("</DataArray>\n</CellData>\n");

    out.push_str("</Piece>\n</UnstructuredGrid>\n</VTKFile>\n");
    Ok(out)
}

/// Write a steady field (`u`, `v`, `p` cell data) to a `.vtu` file.
pub fn write_vtu(
    path: &Path,
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
) -> IoResult<()> {
    write_vtu_with_fields(path, mesh, u, v, p, &[])
}

/// Like [`write_vtu`], with extra named cell-data scalar fields.
pub fn write_vtu_with_fields(
    path: &Path,
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    extra_fields: &[(&str, &[f64])],
) -> IoResult<()> {
    let text = render_vtu_with_fields(mesh, u, v, p, extra_fields)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| IoError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    std::fs::write(path, text).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })
}

/// Render a steady field as legacy VTK (ASCII `UNSTRUCTURED_GRID`) text.
///
/// Cell data: scalars `u`, `v`, `p` and vector `velocity` (z = 0).
/// VTK cell types: 5 (triangle), 9 (quad).
pub fn render_vtk_legacy(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
) -> IoResult<String> {
    render_vtk_legacy_with_fields(mesh, u, v, p, &[])
}

/// Like [`render_vtk_legacy`], with extra named cell-data fields.
pub fn render_vtk_legacy_with_fields(
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    extra_fields: &[(&str, &[f64])],
) -> IoResult<String> {
    let n_cells = mesh.n_cells();
    check_len("u", u, n_cells)?;
    check_len("v", v, n_cells)?;
    check_len("p", p, n_cells)?;
    for (name, values) in [("u", u), ("v", v), ("p", p)] {
        if values.iter().any(|x| !x.is_finite()) {
            return Err(IoError::FieldMismatch(format!(
                "field `{name}` contains non-finite values"
            )));
        }
    }
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# vtk DataFile Version 3.0\nopenflow-rs steady field\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS {} double",
        mesh.n_nodes()
    );
    for node in mesh.nodes() {
        let _ = writeln!(out, "{:.17e} {:.17e} 0", node[0], node[1]);
    }
    let connectivity_len: usize = mesh.cells().iter().map(|cell| cell.len() + 1).sum();
    let _ = writeln!(out, "CELLS {n_cells} {connectivity_len}");
    for cell in mesh.cells() {
        let _ = write!(out, "{}", cell.len());
        for node in cell {
            let _ = write!(out, " {node}");
        }
        out.push('\n');
    }
    let _ = writeln!(out, "CELL_TYPES {n_cells}");
    for cell in mesh.cells() {
        let vtk_type = match cell.len() {
            3 => 5,
            4 => 9,
            other => {
                return Err(IoError::FieldMismatch(format!(
                    "cell with {other} nodes has no VTK type mapping (Tri3/Quad4 only)"
                )))
            }
        };
        let _ = writeln!(out, "{vtk_type}");
    }
    for (name, values) in extra_fields {
        check_len(name, values, n_cells)?;
        if values.iter().any(|x| !x.is_finite()) {
            return Err(IoError::FieldMismatch(format!(
                "field `{name}` contains non-finite values"
            )));
        }
    }
    let _ = writeln!(out, "CELL_DATA {n_cells}");
    for (name, values) in [("u", u), ("v", v), ("p", p)]
        .into_iter()
        .chain(extra_fields.iter().copied())
    {
        let _ = writeln!(out, "SCALARS {name} double 1\nLOOKUP_TABLE default");
        for value in values {
            let _ = writeln!(out, "{value:.17e}");
        }
    }
    out.push_str("VECTORS velocity double\n");
    for i in 0..n_cells {
        let _ = writeln!(out, "{:.17e} {:.17e} 0", u[i], v[i]);
    }
    Ok(out)
}

/// Write a steady field to a legacy `.vtk` file.
pub fn write_vtk_legacy(
    path: &Path,
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
) -> IoResult<()> {
    write_vtk_legacy_with_fields(path, mesh, u, v, p, &[])
}

/// Like [`write_vtk_legacy`], with extra named cell-data fields.
pub fn write_vtk_legacy_with_fields(
    path: &Path,
    mesh: &UnstructuredMesh,
    u: &[f64],
    v: &[f64],
    p: &[f64],
    extra_fields: &[(&str, &[f64])],
) -> IoResult<()> {
    let text = render_vtk_legacy_with_fields(mesh, u, v, p, extra_fields)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| IoError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    std::fs::write(path, text).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })
}

/// One entry of a ParaView `.pvd` time-series collection.
#[derive(Debug, Clone, PartialEq)]
pub struct PvdEntry {
    /// Physical time of the snapshot.
    pub timestep: f64,
    /// Snapshot file name/path relative to the `.pvd` file
    /// (conventionally `step_XXXX.vtu` or `snapshots/step_XXXX.vtu`).
    pub file: String,
}

/// Render a ParaView `.pvd` collection as XML text.
///
/// Entries must be non-empty, have finite strictly increasing timesteps
/// and non-empty file names; violations are structured errors rather
/// than a silently broken collection.
pub fn render_pvd(entries: &[PvdEntry]) -> IoResult<String> {
    if entries.is_empty() {
        return Err(IoError::FieldMismatch(
            "pvd collection needs at least one snapshot entry".to_owned(),
        ));
    }
    for (i, entry) in entries.iter().enumerate() {
        if !entry.timestep.is_finite() {
            return Err(IoError::FieldMismatch(format!(
                "pvd entry {i} has non-finite timestep {}",
                entry.timestep
            )));
        }
        if entry.file.trim().is_empty() {
            return Err(IoError::FieldMismatch(format!(
                "pvd entry {i} has an empty file name"
            )));
        }
        if i > 0 && entry.timestep <= entries[i - 1].timestep {
            return Err(IoError::FieldMismatch(format!(
                "pvd timesteps must strictly increase ({} then {})",
                entries[i - 1].timestep,
                entry.timestep
            )));
        }
    }
    let mut out = String::new();
    out.push_str(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
         <VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n\
         <Collection>\n",
    );
    for entry in entries {
        let _ = writeln!(
            out,
            "<DataSet timestep=\"{:.17e}\" group=\"\" part=\"0\" file=\"{}\"/>",
            entry.timestep,
            xml_escape(&entry.file)
        );
    }
    out.push_str("</Collection>\n</VTKFile>\n");
    Ok(out)
}

/// Write a ParaView `.pvd` time-series collection referencing snapshot
/// VTU files (see [`render_pvd`] for validation).
pub fn write_pvd(path: &Path, entries: &[PvdEntry]) -> IoResult<()> {
    let text = render_pvd(entries)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| IoError::Fs {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    std::fs::write(path, text).map_err(|source| IoError::Fs {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cfd_core::mesh::{BoundaryCondition, Patch};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn tiny_mesh() -> Result<UnstructuredMesh, cfd_core::CoreError> {
        let wall = BoundaryCondition::Wall {
            velocity: [0.0, 0.0],
        };
        UnstructuredMesh::quad_grid(
            2,
            1,
            [
                Patch::new("west", wall),
                Patch::new("east", wall),
                Patch::new("south", wall),
                Patch::new("north", wall),
            ],
            |x, y| [x, y],
        )
    }

    #[test]
    fn snapshot_names_are_zero_padded() {
        assert_eq!(snapshot_file_name(42), PathBuf::from("step_0042.vtu"));
        assert_eq!(snapshot_file_name(12345), PathBuf::from("step_12345.vtu"));
    }

    #[test]
    fn renders_structurally_complete_vtu() -> TestResult {
        let mesh = tiny_mesh()?;
        let text = render_vtu(&mesh, &[1.0, 2.0], &[0.0, 0.5], &[3.0, 4.0])?;
        assert!(text.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(text.contains("NumberOfPoints=\"6\" NumberOfCells=\"2\""));
        for name in [
            "connectivity",
            "offsets",
            "types",
            "u",
            "v",
            "p",
            "velocity",
        ] {
            assert!(text.contains(&format!("Name=\"{name}\"")), "missing {name}");
        }
        // Offsets end at total connectivity length; both cells are quads.
        assert!(text.contains("\n4\n8\n"));
        assert_eq!(text.lines().filter(|line| *line == "9").count(), 2);
        assert!(text.trim_end().ends_with("</VTKFile>"));
        Ok(())
    }

    #[test]
    fn renders_turbulence_fields_in_vtu_and_legacy() -> TestResult {
        let mesh = tiny_mesh()?;
        let k = [0.01, 0.02];
        let omega = [10.0, 20.0];
        let nut = [1.0e-4, 2.0e-4];
        let fields: [(&str, &[f64]); 3] = [("k", &k), ("omega", &omega), ("nut", &nut)];
        let text = render_vtu_with_fields(&mesh, &[1.0, 2.0], &[0.0, 0.0], &[0.0, 0.0], &fields)?;
        for name in ["k", "omega", "nut"] {
            assert!(text.contains(&format!("Name=\"{name}\"")), "missing {name}");
        }
        let legacy =
            render_vtk_legacy_with_fields(&mesh, &[1.0, 2.0], &[0.0, 0.0], &[0.0, 0.0], &fields)?;
        for name in ["k", "omega", "nut"] {
            assert!(
                legacy.contains(&format!("SCALARS {name} double")),
                "missing {name}"
            );
        }
        assert!(render_vtu_with_fields(
            &mesh,
            &[1.0, 2.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[("k", &[0.01])]
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn rejects_mismatched_or_nonfinite_fields() -> TestResult {
        let mesh = tiny_mesh()?;
        assert!(matches!(
            render_vtu(&mesh, &[1.0], &[0.0, 0.0], &[0.0, 0.0]),
            Err(IoError::FieldMismatch(_))
        ));
        assert!(matches!(
            render_vtu(&mesh, &[f64::NAN, 0.0], &[0.0, 0.0], &[0.0, 0.0]),
            Err(IoError::FieldMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn write_vtu_round_trips_to_disk() -> TestResult {
        let mesh = tiny_mesh()?;
        let dir = std::env::temp_dir().join("openflow-rs-vtu-test");
        let path = dir.join("field.vtu");
        write_vtu(&path, &mesh, &[1.0, 2.0], &[0.0, 0.0], &[0.0, 0.0])?;
        let text = std::fs::read_to_string(&path)?;
        assert!(text.contains("NumberOfCells=\"2\""));
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
    #[test]
    fn renders_structurally_complete_pvd() -> TestResult {
        let entries = vec![
            PvdEntry {
                timestep: 0.0,
                file: "step_0000.vtu".to_owned(),
            },
            PvdEntry {
                timestep: 0.5,
                file: "snapshots/step_0010.vtu".to_owned(),
            },
            PvdEntry {
                timestep: 1.0,
                file: "snapshots/step_0020.vtu".to_owned(),
            },
        ];
        let text = render_pvd(&entries)?;
        assert!(text.contains("<VTKFile type=\"Collection\""));
        assert_eq!(text.matches("<DataSet ").count(), 3);
        assert!(text.contains("file=\"snapshots/step_0010.vtu\""));
        assert!(text.trim_end().ends_with("</VTKFile>"));
        // Write + read back.
        let dir = std::env::temp_dir().join("openflow-rs-pvd-test");
        let path = dir.join("result.pvd");
        write_pvd(&path, &entries)?;
        assert_eq!(std::fs::read_to_string(&path)?, text);
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn pvd_rejects_empty_or_nonincreasing_entries() {
        assert!(render_pvd(&[]).is_err());
        let bad = vec![
            PvdEntry {
                timestep: 1.0,
                file: "a.vtu".to_owned(),
            },
            PvdEntry {
                timestep: 1.0,
                file: "b.vtu".to_owned(),
            },
        ];
        assert!(matches!(render_pvd(&bad), Err(IoError::FieldMismatch(_))));
        let nan = vec![PvdEntry {
            timestep: f64::NAN,
            file: "a.vtu".to_owned(),
        }];
        assert!(render_pvd(&nan).is_err());
    }
}
