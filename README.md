# openflow-rs

开源 2D 有限体积法（FVM）流体仿真软件：**纯 Rust 数值内核 + Fluent 级工程验证 +
SolidCraft 式 AI 闭环 MCP 控制架构**。目标收官版本 v0.7.0（含稳态/瞬态求解器、
卡门涡街动画、旋转机械 MRF 离心叶轮与完整 MCP 工具链）。

## 架构（四 Crate，职责边界严禁越界）

| Crate | 职责 |
|---|---|
| `crates/cfd-core` | 纯数值计算内核，**严格零 I/O**（不读写文件、不调子进程、不打印日志），仅通过回调/令牌与外部交互 |
| `crates/cfd-io` | 网格与场文件 I/O：Gmsh `.msh` 4.1 解析（含多区域 2D Physical Surface）、VTK/VTU 写出、ParaView `.pvd` 时间序列导出；`case.toml`/JSON 解析 |
| `crates/cfd-cli` | 命令行入口，与 MCP 共用同一 `CaseDefinition` 声明式配置及完全一致的默认参数 |
| `crates/cfd-mcp` | stdio MCP 服务端（rmcp + tokio + schemars，Phase 3 接入协议层），按 `config/state/runner/tools/mesh_gen/render` 拆分 |

工程红线（Phase 0 起生效）：全程 `f64`；`thiserror` 结构化错误；生产与库代码
零 `unwrap()`/`expect()`/`panic!()`（workspace clippy lints 强制）；热循环零堆分配
（Phase 1 起）；MCP stdout 只输出合法 JSON-RPC 帧、日志走 stderr。

已固化的数值约定（详见各模块文档）：稳态 `limiter_k = 5.0`、瞬态 `1.0`；
压力 PCG 内迭代相对容差默认 `0.05`（IC(0) 预条件）；瞬态默认 BDF2；
`wall_force` 为流体作用在壁面上的力（顺流阻力 `Fx > 0`）。

外部工具：划网格与出图统一子进程调用同一 Python 环境的 `gmsh` + `matplotlib`。
解释器解析顺序：`OPENFLOW_PYTHON` → 本地 `.venv/bin/python` → `python3`。

## 快速开始

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # 若 cargo 不在 PATH
cargo test --workspace
cargo run -p cfd-cli -- default-case
cargo run -p cfd-cli -- validate-case case.toml
```

Python 环境（Gmsh + Matplotlib）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install gmsh matplotlib
.venv/bin/python -c "import gmsh, matplotlib"
```

> 注意：Python `gmsh` 需要系统库 `libGLU.so.1`（Ubuntu 包 `libglu1-mesa`）。
> 缺失时 import 会失败；安装系统包需要管理员批准，项目不会静默跳过该验证。

## 分阶段路线与验收

| Phase | 交付 | 量化验收门禁 | Tag |
|---|---|---|---|
| 0 | 骨架与工程底座：4-crate workspace、Git/CI、`CaseDefinition`/`SolveControl`、环境检查 | fmt/clippy/test 全绿；确认 Gmsh 可导入 | v0.1.0 |
| 1 | 稳态双路径内核与加速（结构化方腔基准 + 非结构化 SIMPLE、扩展 LSQ、Venkatakrishnan、Rhie-Chow、IC(0)+PCG、inletOutlet、后处理） | Ghia 方腔 Re=100/400/1000；38.7° 倾斜与 AR=8 网格收敛至 <1e-6 且 IC(0)/0.05 内迭代显著下降；Poiseuille `Fx>0` | v0.4.0 |
| 2 | 真实 Gmsh 稳态几何（后台阶 1:2 突扩、圆柱绕流 Re=20/40） | 后台阶 Re=100 `xr/h≈2.85–3.2`；圆柱 Re=20/40 `Cd`/`Lw/D` 达标 | v0.4.1 |
| 3 | SolidCraft 式 MCP 闭环（多算例 CaseManager、异步/进度/取消、网格/后处理/无头出图） | 真实 stdio JSON-RPC E2E 全链路 | v0.5.0 |
| 4 | 瞬态 PIMPLE 与卡门涡街（BDF1/BDF2、时间一致 Rhie-Chow、`.pvd`、GIF） | Couette 时间收敛阶 ≈1/≈2；圆柱 Re=100 `St∈[0.162,0.175]` 等 | v0.6.0 |
| 5 | 旋转机械 MRF 与 2D 离心叶轮（多区域 CellZone、绝对速度 MRF、叶片扫掠通量、wall_torque） | Taylor-Couette 扭矩误差 <2.5%；叶轮 `0<η<1`；MCP E2E | v0.7.0 |

## 当前状态

**Phase 0 已验收（`v0.1.0`，2026-12-15）**：4-crate 骨架、共享
`CaseDefinition`（toml/JSON 实测解析）、`SolveControl` 取消/进度契约、MCP
模块拆分与工具目录、CI 与 `.gitignore` 已落地。门禁实测全绿：
`cargo fmt --check`、`cargo clippy --workspace --all-targets -- -D warnings`
（无警告）、`cargo test --workspace`（26 个测试全过）；经批准安装
`libglu1-mesa` 后，`.venv` 内 Python 3.12.3 的 `gmsh 4.15.2` 与
`matplotlib 3.11.2` 均可导入，且 Gmsh 单位方冒烟划网格成功（242 个二维单元）。
环境与门禁明细见 [`validation/phase0.json`](validation/phase0.json)。
求解器数值内核自 Phase 1 开始，未实现功能一律返回结构化 `NotImplemented`
错误，不做假配置。
