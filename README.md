# openflow-rs

开源 2D 有限体积法（FVM）流体仿真软件：**纯 Rust 数值内核 + Fluent 级工程验证 +
SolidCraft 式 AI 闭环 MCP 控制架构**。**当前版本 v1.0.0**（Phase 0–5 于 v0.7.0 收官：
稳态/瞬态求解器、卡门涡街动画、旋转机械 MRF 离心叶轮与完整 MCP 工具链；
Phase 6 补齐开源展示、多算例对比、二进制网格与多入口剖面；
Phase 7 求解器性能与时间积分升级：rayon 多核并行、平滑聚合 AMG 预条件器、
自适应时间步 + 严格变步长 BDF2；
Phase 8 离心叶轮工程化：后弯叶片 + 加长无叶扩压段、
`run_parameter_sweep` 参数扫描与 Q-H-η 性能曲线自动出图；
Phase 9 Menter k-ω SST 湍流模型 + 自动壁面处理，
平板湍流边界层 Cf 与高雷诺数叶轮 Q-H-η 定量验证，第二阶段收官；
Phase 10 正式版精修：SST 审计修复（MRF 标量通量真 bug）、湍流后台阶基准、
叶片边界层网格、URANS 时均与 BVH 壁面距离，v1.0.0 正式发布）。

![卡门涡街涡量动画（圆柱 Re=100，St=0.1648，平均 Cd=1.355，Cl 幅值 0.330）](figures/phase4_karman.gif)

*卡门涡街（Phase 4）：全域圆柱 Re=100 瞬态 PIMPLE，统计窗口 t*∈[120,150]，
St=0.1648、平均 Cd=1.355、Cl 幅值 0.330，出口回流 0。*

![2D 离心叶轮 MRF（6 叶片，Re_omega=128，eta=0.512）](figures/phase5_impeller.png)

*离心叶轮 MRF（Phase 5）：6 叶片径向直叶片，Re_ω=128，
Δp_total=2.078、Q=0.505、Tz=1.024、水力效率 η=0.512。*

![平板湍流边界层 Cf(x) 对比 White 关联式（Re_L=2e6，平均误差 +1.6%）](figures/phase9_flatplate_cf.png)

*平板 SST（Phase 9）：零压力梯度、Re_L=2e6、首层 y+≈0.85，
Cf(x) 对 White/Schoenherr 关联式在 x∈[0.5,1.95] 平均误差 +1.64%、
最大 3.10%。*

![高 Re 叶轮 SST Q-H-eta 性能曲线（Re_omega=2e4，BEP Q=1.810，eta=0.849）](figures/phase9_impeller_performance_curve.png)

*高雷诺数叶轮 SST（Phase 9）：后弯 6 叶片、Re_ω=2e4，6 个流量点，
Δp_total(Q) 单调下降、η(Q) 内峰 BEP 在 Q=1.810、η=0.849
（残差平台与指标口径见 Phase 9 说明，如实记录）。*

![后弯叶轮 Q-H-eta 性能曲线（BEP Q=0.804，eta=0.620）](figures/phase8_performance_curve.png)

*泵性能曲线（Phase 8）：后弯 6 叶片（β2=40°）+ 加长无叶扩压段，
7 个流量点 sweep，Δp_total(Q) 单调下降、η(Q) 先升后降，
BEP 在 Q=0.804、η=0.620、Δp_total=1.840，全工况出口回流 0。*

![圆柱绕流（Re=20/40，Cd 与尾迹长达标）](figures/phase2_cylinder.png)

*圆柱绕流（Phase 2）：镜像半域真实 Gmsh 网格，Re=20 时 Cd=2.096、Lw/D=0.948；
Re=40 时 Cd=1.560、Lw/D=2.307。*

## 核心特性速览

- **稳态 SIMPLE**：非结构化面基网格、扩展邻居 LSQ 梯度、Van Leer/二阶迎风延迟修正 +
  Venkatakrishnan 限制器、Rhie-Chow、动量 BiCGSTAB、压力 PCG + CSR IC(0)（Jacobi 可切换）、
  压力出口 inletOutlet 回流稳定化；Ghia 方腔 Re=100/400/1000、后台阶、圆柱绕流定量达标。
- **瞬态 PIMPLE**：BDF1/BDF2（默认 BDF2）、Choi 1999 时间一致 Rhie-Chow、CFL 监控、
  每步力时程、`.pvd` + 快照序列、涡量 GIF；Couette 时间阶 0.993/2.016，卡门涡街 St 达标。
- **旋转机械 MRF**：多区域 cell_zones、绝对速度公式（相对通量 + 仅科氏源项）、
  非圆叶片真实扫掠通量、wall_torque 含 −μω 曲率修正；Taylor-Couette 双区扭矩误差 0.046%。
- **AI 闭环 MCP**：15 个工具（网格生成/检查、多算例状态机、异步求解+进度+取消、
  力/扭矩查询、采样、导出、无头出图、多算例横向对比 `compare_cases`、
  参数扫描 `run_parameter_sweep` + Q-H-η 性能曲线出图），
  stdout 纯 JSON-RPC；Gmsh 划网格与 matplotlib 出图统一 Python 子进程。
- **基础 IO**：Gmsh `.msh` 4.1 ASCII + **二进制**解析（同等校验）、多入口各自独立
  速度/剖面（均匀/抛物线/径向）、VTK/VTU/PVD 导出、`case.toml`/JSON 声明式配置。
- **叶轮工程化（Phase 8）**：后弯对数螺旋叶片（`blade_outlet_angle_deg` β2，
  默认 40°，β 自眼圈近径向渐变至 β2；β2=90° 精确退化为 Phase 5 径向直叶片）、
  加长无叶扩压段（`outer_radius` 可设 1.5–1.8）、几何参数结构化校验；
  `run_parameter_sweep` 扫入口径向速度/ω/叶片数/β2（失败点不中断整批、
  进度通知、取消语义、固定网格最近工况 warm-start 延拓）；
  `render_case_result kind="performance_curve"` 双轴 Q-H-η 曲线标注 BEP。
- **性能（Phase 7）**：rayon 多核并行（SpMV/LSQ 梯度/限制器/Rhie-Chow/归约，粗分块
  避免 fork/join 开销，小网格自动串行）、平滑聚合 AMG 压力预条件器
  （`pressure_preconditioner = "auto"|"ic0"|"amg"|"jacobi"`，默认 auto：
  <8k 单元 IC(0)、≥8k AMG）、自适应时间步（`adaptive_dt` + `target_cfl`，
  严格变步长 BDF2 系数）；线程数 `num_threads` / 环境变量 `OPENFLOW_THREADS`。
- **湍流模型（Phase 9）**：Menter k-ω SST（`turbulence_model = "k_omega_sst"`，
  默认 `laminar` 零回归）：k/ω 输运（扩散 μ+σk·μt / μ+σω·μt）、精确壁面距离
  （到最近壁面面的点-线段距离，预计算复用）、混合函数 F1/F2、交叉扩散 CDkω
  （Menter 下限裁剪 + 隐式线性化）、Bradshaw 限制器、产生限制器
  Pk≤10β*ρkω、破坏项隐式入对角 + 正定性裁剪；自动壁面处理
  （Spalding 壁面律：y+<5 低 Re ωw=6ν/(β1·y1²)，y+∈[30,300] 对数律壁面函数
  平滑过渡，有效 τw=ρ·uτ²）；入口湍流强度 I 与涡粘比 μt/μ 可设
  （默认 I=0.05、μt/μ=10）；VTU 含 k/omega/nut 场，render 新增
  `nut` 涡粘比云图与 `yplus` 诊断，compare_cases/summary 含 y+ 统计与
  湍流指标；稳态与瞬态 PIMPLE 均已接通（瞬态标量方程含 BDF 时间项）。
- **工程红线**：四 crate 职责边界（cfd-core 零 I/O）、全程 f64、thiserror 结构化错误、
  生产代码零 unwrap/expect/panic、热循环零堆分配；每阶段 fmt/clippy/test 全绿 + 量化验收。

### 典型 MCP 闭环调用示例

AI 客户端连接 `cfd-mcp`（stdio）后，一次圆柱绕流对比的工具调用链：

```jsonc
// 1) 生成网格（模板或 custom_geo）
generate_mesh      {"template": "cylinder",
                    "parameters": {"surface_size": 0.03, "near_size": 0.07, "wake_size": 0.14}}
// 2) 建两个工况（Re=20 / Re=40，共享 CaseDefinition 默认值）
create_or_update_case {"mesh_id": "mesh-0001",
                       "case": {"name": "cyl-re20", "dynamic_viscosity": 0.05, ...}}
create_or_update_case {"mesh_id": "mesh-0001",
                       "case": {"name": "cyl-re40", "dynamic_viscosity": 0.025, ...}}
// 3) 异步求解（带 progressToken 推送 notifications/progress，可随时 cancel_simulation）
start_simulation   {"case_id": "case-0001", "timeout_seconds": 900}
start_simulation   {"case_id": "case-0002", "timeout_seconds": 900}
// 4) 横向对比 + 出图
compare_cases      {"case_ids": ["case-0001", "case-0002"], "symmetry_multiplier": 2.0}
render_case_result {"case_id": "case-0001", "kind": "vorticity"}
// 5) 叶轮性能曲线：后弯叶片网格 -> 流量 sweep -> Q-H-eta 出图（Phase 8）
generate_mesh      {"template": "impeller",
                    "parameters": {"blades": 6, "blade_outlet_angle_deg": 40,
                                   "backward_curved": true, "outer_radius": 1.3,
                                   "surface_size": 0.035}}
run_parameter_sweep {"parameter": "inlet_radial_velocity",
                     "values": [0.25, 0.40, 0.55, 0.70, 0.90, 0.15, 0.08],
                     "mesh_id": "mesh-0002", "case": {"name": "impeller-bc40", ...}}
render_case_result {"kind": "performance_curve",
                    "case_ids": ["case-0003", "...", "case-0009"]}
```

`compare_cases` 返回每算例的网格规模、收敛/迭代/耗时、Cd/Cl（瞬态另含 St）、
叶轮工况的 Q/Δp_total/Tz/η、出口回流占比与质量不平衡；不适用指标为 `null` 并注明口径。

## 架构（四 Crate，职责边界严禁越界）

| Crate | 职责 |
|---|---|
| `crates/cfd-core` | 纯数值计算内核，**严格零 I/O**（不读写文件、不调子进程、不打印日志），仅通过回调/令牌与外部交互 |
| `crates/cfd-io` | 网格与场文件 I/O：Gmsh `.msh` 4.1 ASCII + 二进制解析（含多区域 2D Physical Surface）、VTK/VTU 写出、ParaView `.pvd` 时间序列导出；`case.toml`/JSON 解析 |
| `crates/cfd-cli` | 命令行入口，与 MCP 共用同一 `CaseDefinition` 声明式配置及完全一致的默认参数 |
| `crates/cfd-mcp` | stdio MCP 服务端（rmcp + tokio + schemars，独立 binary `cfd-mcp`），按 `config/state/runner/tools/mesh_gen/render/lib` 拆分 |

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
cargo run --release -p cfd-cli -- inspect-mesh validation/phase2/cylinder_half.msh
cargo run --release -p cfd-cli -- solve validation/phase2/cylinder_re40.toml \
    --output /tmp/cylinder_re40.vtu --summary /tmp/cylinder_re40.json
.venv/bin/python scripts/validate_phase2.py   # Phase 2 量化验收（约 7 分钟）
cargo build --release -p cfd-mcp              # MCP 服务端 binary
./target/release/cfd-mcp                      # stdio MCP（stdout 只输出 JSON-RPC）
.venv/bin/python scripts/validate_phase3.py   # Phase 3 MCP E2E 验收
.venv/bin/python scripts/validate_phase4.py   # Phase 4 瞬态验收（Couette 阶数 + 卡门 t*=150 + MCP E2E，约 29 分钟）
cargo run --release -p cfd-cli -- solve validation/phase4/karman_re100.toml \
    --output-dir /tmp/karman-out   # 瞬态 PIMPLE：snapshots/ + result.pvd + force_history.json
.venv/bin/python scripts/validate_phase5.py   # Phase 5 MRF 验收（Couette 双区扭矩 + 4/6 叶片叶轮 + MCP E2E，约 80 s 不含构建）
.venv/bin/python scripts/validate_phase6.py   # Phase 6 验收（二进制 .msh 一致性 + compare_cases + 双入口 E2E）
.venv/bin/python scripts/validate_phase7.py   # Phase 7 验收（性能矩阵 + 变步 Couette + 自适应 dt，约数分钟）
.venv/bin/python scripts/validate_phase8.py   # Phase 8 验收（后弯叶轮 7 点 sweep + Q-H-eta + 径向回归，约 80 s 不含构建）
```

MCP 服务端配置（环境变量）：`OPENFLOW_CASES_DIR`（算例根目录，默认
`./cases`，每算例独立子目录落盘 `case.toml`/`summary.json`/`result.vtu`）、
`OPENFLOW_PYTHON`（Gmsh/matplotlib 解释器，默认本地 `.venv/bin/python`
→ `python3`）。在 MCP 客户端中将命令指向 `target/release/cfd-mcp`
（工作目录设为仓库根）即可。工具清单（15 个）：`generate_mesh`
（channel/backward_step/cylinder/impeller/custom_geo）、`inspect_mesh`、
`create_or_update_case`、`start_simulation`（异步 + `timeout_seconds` +
取消 + `notifications/progress`）、`get_case_status`、`cancel_simulation`、
`list_cases`、`query_wall_forces`（瞬态含力时程）、`query_wall_torque`、`sample_line`、
`get_centerline_profile`、`export_case_result`（VTU/VTK/PVD 快照序列）、
`render_case_result`（velocity/pressure/streamlines/residuals/centerline/
vorticity/force_history/animation GIF，支持 `xlim`/`ylim`；
`performance_curve` 双轴 Q-H-η 曲线，Phase 8）、
`compare_cases`（多算例横向对比表，Phase 6）、
`run_parameter_sweep`（参数扫描：入口径向速度/ω/叶片数/β2，
失败点结构化标注不中断整批，Phase 8）。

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
| 6 | 开源展示与基础补全（README 成果图、`compare_cases`、二进制 `.msh`、多入口独立剖面） | 二进制/ASCII 解析一致；compare_cases E2E；双入口流量比实测 | v0.7.1 |
| 7 | 求解器性能与时间积分升级（rayon 并行、平滑聚合 AMG、自适应 dt + 变步长 BDF2） | 三规模性能矩阵大网格综合提速 ≥2.5×；变步 Couette 二阶；Karman 零回归 | v0.8.0 |
| 8 | 离心叶轮工程化（后弯叶片 β2、加长无叶扩压段、`run_parameter_sweep`、Q-H-η 性能曲线） | ≥5 流量点残差/质量 <1e-6、设计点出口回流 <10%、Δp(Q) 下降、η(Q) 内峰 BEP；径向直叶片回归 | v0.8.5 |
| 9 | Menter k-ω SST 湍流 + 自动壁面处理 + 高 Re 叶轮 | 平板 Re_L=2e6 Cf 对 White 关联式误差 ≤10%、u+(y+) 对数律量化；高 Re 叶轮 Re_ω=2e4 ≥5 点 Q-H-η、Δp(Q) 下降、BEP 内峰、y+/μt/μ/回流逐点报告；湍流 MCP E2E；层流回归零退化 | v0.9.0 |
| 10 | 正式版精修（SST 审计修复、湍流后台阶基准、叶片边界层网格、URANS 时均、BVH 壁面距离） | 原 15 项门禁通过 12 项；3 项未达（对数律斜率、深度小流量 Δp 严格单调、半窗统计）经用户裁决接受修订口径如实记录，见 Phase 10 说明与已知限制 | v1.0.0 |

## 当前状态

**Phase 1 已验收（`v0.4.0`，2026-12-15）**：稳态双路径内核落地于
`cfd-core`（零 I/O）：

- 非结构化面基 `UnstructuredMesh` SIMPLE：扩展邻居模板 LSQ 梯度
  （Tri3 误差收敛有单元测试）、Van Leer/二阶迎风延迟修正 +
  Venkatakrishnan 限制器（稳态 `limiter_k=5.0`）、Rhie-Chow 插值、
  过松弛非正交扩散分解、动量 BiCGSTAB、压力 PCG + CSR IC(0)
  （仅下三角 `L`、对角偏移兜底，Jacobi 可切换）、默认
  `pressure_inner_tolerance=0.05`、压力出口 `inletOutlet` 回流稳定化
  与回流面诊断、与网格加密无关的残差归一化。强非正交网格
  （>10°）自动启用 2 轮非正交校正器（38.7° 倾斜网格单校正器会发散，
  实测后固化的经验）。
- 结构化方腔基准（Van Leer TVD，仅内部回归对照）。
- 后处理 `postprocess.rs`：`wall_force`（流体作用在壁面上，
  顺流 `Fx>0`）、壁面法向有限差分切应力
  `tau_w = mu (u_P-u_w)_parallel / d_perp`、质量守恒与出口回流诊断；
  `wall_torque` 接口含 `-mu*omega` 曲率修正（Phase 5 验证）。

量化验收（`scripts/validate_phase1.py` 可复现，明细见
[`validation/phase1.json`](validation/phase1.json)，图见 `figures/`）：

| 算例 | 结果 |
|---|---|
| Ghia 方腔 96×96 非结构化 Re=100/400/1000 | 残差 <1e-6；max\|Δu\| = 0.0033/0.0048/0.0102，max\|Δv\| = 0.0073/0.0025*/0.0043（*Re=400 剔除 Ghia 已知异常点 v(0.9063)=-0.23827，含该点 max\|Δv\|=0.145，如实记录） |
| Ghia 方腔 96×96 结构化 Re=100/400/1000 | 残差 <1e-6；max\|Δu\| = 0.0033/0.0043/0.0086，max\|Δv\| = 0.0074/0.0024*/0.0043 |
| 38.7° 倾斜方腔 Re=100（48×48） | 364 步收敛至 9.9e-7 |
| AR=8 各向异性方腔 Re=100（16×128） | 两组均收敛 <1e-6（外迭代均为 1338）；压力内迭代/外步 IC(0)+0.05 为 16.6，Jacobi+0.01 为 339.3，**降低 20.4×** |
| Poiseuille 管道 4×1（80×20） | 上下壁 `Fx` 均为正，总 `Fx=0.4776`（解析 0.48，误差 0.50%），质量相对不平衡 1.3e-8，出口回流面 0 |

工程门禁：`cargo fmt --check`、`cargo clippy --workspace --all-targets
-- -D warnings`、`cargo test --workspace` 全绿。Phase 0 环境与门禁明细见
[`validation/phase0.json`](validation/phase0.json)。

**Phase 2 已验收（`v0.4.1`，2026-12-15）**：真实 Gmsh 稳态几何落地：

- `cfd-io` 实现 Gmsh `.msh` 4.1 ASCII 解析（节点、Tri3/Quad4、Physical
  命名、entity 映射；物理曲线→边界 patch、物理曲面→cell_zones，为
  Phase 5 多区域 MRF 预留；二进制/不支持单元类型结构化报错）与稳态
  VTU 写出（ParaView 可读，cell data `u/v/p/velocity`）；`.pvd` 仍为
  Phase 4 的结构化 `NotImplemented`。
- `CaseDefinition` 新增 per-patch 边界赋值（wall/inlet/pressure_outlet/
  symmetry、抛物线入口剖面、参考长度/速度），CLI 与 MCP 共用；未赋值
  patch 按名称推断。CLI 新增 `inspect-mesh` 与 `solve`（case.toml/JSON +
  `.msh` → JSON summary + VTU）。
- 算例固化于 `validation/phase2/`（case.toml + 代表性 `.msh` 入库，
  共约 2.4 MB；`scripts/generate_phase2_meshes.py` 用 Gmsh Python API
  可复现生成，`scripts/validate_phase2.py` 全量验收）。

量化验收（明细见 [`validation/phase2.json`](validation/phase2.json)，
图 `figures/phase2_backward_step.png`、`figures/phase2_cylinder.png`；
三算例残差均 <1e-6、出口回流面均为 0、质量相对不平衡 ≤2.3e-9）：

| 算例 | 网格 | 结果 | 门禁/参考 |
|---|---|---|---|
| 后台阶 1:2，`Re_D=U_mean·2h/ν=100`（`Re_h=50`），抛物线入口 | 20,160 Quad4 | `xr/h=2.904`（下壁 τw 变号），1064 步 | [2.85, 3.2]；Erturk 2.922 |
| 圆柱镜像半域 Re=20（阻塞比 D/30） | 22,349 Tri3 | `Cd=2.096`（压 1.261+粘 0.835），`Lw/D=0.948`，1689 步 | Cd [2.00, 2.15]，Lw/D [0.90, 0.95]；Dennis & Chang 2.05/0.94 |
| 圆柱镜像半域 Re=40 | 22,349 Tri3 | `Cd=1.560`（压 1.022+粘 0.538），`Cl=0`（镜像对称精确），`Lw/D=2.307`，1172 步 | Cd [1.50, 1.61]，Lw/D [2.20, 2.35]；Dennis & Chang 1.52/2.35 |

口径说明：`Lw` 自圆柱后缘（`x=D/2`）量至中心线 `u=0` 交点；半域
`Fx` 加倍得全圆柱阻力，半域 `Fy` 与镜像相消故 `Cl=0`。圆柱算例
case 级动量松弛 0.8（共享默认 0.7，粗网格核查 Cd 不变、迭代近半）。
未实现功能（瞬态 PIMPLE、MRF、`.pvd`）一律返回结构化
`NotImplemented` 错误，不做假配置。

**Phase 3 已验收（`v0.5.0`，2026-12-15）**：SolidCraft 式 MCP 闭环落地：

- `cfd-mcp` 为真实 rmcp（3.14）+ tokio + schemars stdio 服务端（独立
  binary `cfd-mcp`，启动方式见快速开始）；stdout 严格只输出 JSON-RPC 帧，
  诊断全走 stderr（E2E 逐行断言）。模块保持
  `config/state/runner/tools/mesh_gen/render/lib` 拆分。
- 多算例 `CaseManager` 一步到位：唯一 `case-0001…`/`mesh-0001…` id、
  独立工作目录（`$OPENFLOW_CASES_DIR` 或 `./cases/<id>/`，落盘
  `case.toml`/`summary.json`/`result.vtu`）、
  Created/Running/Completed/Failed/Cancelled 状态机；后台
  `spawn_blocking` 求解，`SolveControl` 取消令牌 + 进度回调，支持
  `timeout_seconds`（超时取消并等待求解线程退出）、随时取消、只读查询
  不阻塞；带 `progressToken` 时推送 `notifications/progress`。
- 13 个工具真实实现（稳态范围）：网格模板 channel/backward_step/
  cylinder/impeller（叶轮为真实几何网格：hub 眼入口、外缘出口、径向
  叶片，MRF 求解属 Phase 5；cylinder 支持 `full_domain=true` 全域
  涡街网格）+ custom_geo；后处理
  wall forces/torque（含 `-mu*omega` 修正）、sample_line、
  centerline（最近单元 LSQ 重构采样）；导出 VTU/legacy VTK（PVD 为
  Phase 4 结构化报错）；matplotlib 无头出图 velocity/pressure（1%–99%
  分位数截断）/streamlines/residuals/centerline/vorticity（对称
  `RdBu_r` 截断并在色标注明），支持 `xlim`/`ylim` 局部放大；
  force_history/animation 为 Phase 4 结构化报错。瞬态/MRF 算例定义可
  接收，求解返回标注 Phase 4/5 的结构化 `not_implemented` 错误。
- Python 子进程规范：Gmsh 划网格与 matplotlib 出图统一子进程，
  解释器 `OPENFLOW_PYTHON` → 本地 `.venv/bin/python` → `python3`，
  180 s 超时 + 进程终止；缺 gmsh/libGLU 返回含修复提示的结构化错误，
  不吐原始堆栈。

量化验收（`scripts/validate_phase3.py` 真实 stdio JSON-RPC E2E 可复现，
明细见 [`validation/phase3.json`](validation/phase3.json)，图
`figures/phase3_cylinder_velocity.png`、
`figures/phase3_cylinder_vorticity.png`；E2E 全程约 26 s，不含 release
构建）：

| 步骤 | 实测结果 |
|---|---|
| initialize / tools/list | 协议 2025-06-18；13 工具齐备且 inputSchema 均为 object schema；stdout 每行合法 JSON-RPC |
| generate_mesh(cylinder) → inspect_mesh | 7,586 Tri3（较 Phase 2 的 22,349 粗化以控制 E2E 时长，surface/near/wake = 0.03/0.07/0.14）；patch/cell_zones/非正交角/长宽比齐备 |
| 异步求解 Re=20 | `start_simulation` 1.3 ms 返回 running；571 步、11.0 s 收敛至残差 9.98e-7，出口回流面 0，质量相对不平衡 3.1e-10；收到 29 条 `notifications/progress`（token 一致、单调）；运行期状态轮询最大耗时 1.2 ms（不阻塞） |
| query_wall_forces | `Cd=2.0837`（半域 `symmetry_multiplier=2`），落在 Phase 2 门禁 [2.00, 2.15] 内，与细网格 2.0959 相差 0.0123；`Fx>0` |
| torque / sample_line / centerline | 扭矩有限（半域加倍 -0.270）；中心线回流区 `u_min=-0.159`，x=8 处尾迹恢复 u=0.493 |
| export / render | VTU 1,247,082 B、VTK 1,219,851 B；velocity/pressure/streamlines/vorticity/residuals/centerline 六种 PNG 均非空（1500×900，66–287 KB）；PVD 与 animation 返回 Phase 4 结构化错误 |
| 其它模板 / custom_geo | channel 400 Quad4、backward_step 1,260、impeller 2,740（inlet/outlet/blades patch 齐备）、custom_geo 486 单元均生成并可 inspect |
| 取消 / 超时 / 瞬态 | 运行中取消 → `cancelled` 且进程不挂死；`timeout_seconds=1` → `failed` + timeout 错误；瞬态算例 → Phase 4 结构化错误 |
| gmsh 缺失 | `OPENFLOW_PYTHON=/usr/bin/python3`（无 gmsh）→ 结构化错误含 pip 安装与 `libglu1-mesa` 修复提示，无原始堆栈 |

工程门禁：`cargo fmt --check`、`cargo clippy --workspace --all-targets
-- -D warnings`、`cargo test --workspace`（65 个测试）全绿。依赖说明：
rmcp 3.14 要求 Rust ≥1.88、schemars 1.x，workspace `rust-version`
相应提升至 1.88。

**Phase 4 已验收（`v0.6.0`，2026-12-15）**：瞬态 PIMPLE 与卡门涡街落地：

- `cfd-core` 新增 `transient.rs`：每时间步外迭代的 PIMPLE，复用稳态
  组装与 IC(0)+PCG（core 零 I/O、预分配工作区、热循环零分配）；
  BackwardEuler（BDF1）与 BDF2（默认 BDF2、第 1 步自动 BDF1 启动），
  瞬态默认 `limiter_k=1.0`；时间一致 Rhie-Chow（Choi 1999）：动量对角
  含 `rho*V_P/dt`（BDF2 为 `1.5*rho*V_P/dt`），面通量补齐
  `(rho*d_f/dt)*(b1*delta^n - b2*delta^{n-1})` 修正（`delta` 为旧步
  面通量与单元插值速度通量之差），消除解对 `dt` 的伪依赖；固定 `dt`
  （要求 `end_time/dt` 为整数以保持 BDF 系数精确）、每步最大 CFL 监控、
  每步壁面力时程 `(t, Fx, Fy, Cd, Cl)`、按间隔快照回调（core 只回调，
  落盘在 io/cli/mcp 层）、取消/进度经 `SolveControl`；出口
  `inletOutlet` 回流稳定化在瞬态同样生效并统计回流面。
- `cfd-io` 实现真实 ParaView `.pvd` 集合 + `step_XXXX.vtu` 快照序列
  （结构校验：条目非空、时刻严格递增、XML 转义）；CLI `solve` 支持
  瞬态 case（`--output-dir` 写 `snapshots/` + `result.pvd` +
  `force_history.json` + JSON summary）；MCP 接入瞬态（共用
  `CaseDefinition` 默认值，`time_step`/`end_time`/`snapshot_interval`/
  `force_patch`/`initial_velocity` 真实生效），`export_case_result`
  支持 PVD，`render_case_result` 新增 `force_history` 与 `animation`
  GIF（matplotlib 子进程 180 s 超时、结构化错误；涡量对称 `RdBu_r`
  截断并在色标注明）；cylinder 网格模板新增 `full_domain=true` 全域
  涡街网格（默认仍为镜像半域）。MCP stdout 纯 JSON-RPC 不变。
- 算例固化于 `validation/phase4/`（`karman_re100.toml` + 全域圆柱
  `.msh` 约 1.1 MB；`scripts/generate_phase4_mesh.py` 可复现生成，
  `scripts/validate_phase4.py` 全量验收约 29 分钟，快照 `.vtu` 序列
  只落 `cases/` 不入库，代表性 GIF 入 `figures/`）。

量化验收（明细见 [`validation/phase4.json`](validation/phase4.json)，
图 `figures/phase4_couette_order.png`、
`figures/phase4_karman_force_history.png`、
`figures/phase4_karman_vorticity.png`、`figures/phase4_karman.gif`）：

启动 Couette 时间收敛阶（单列 1×320 网格，`nu=0.1`，`H=U=1`，
`t=1` 与解析 Fourier 级数对比；`ny=320` 使空间误差远小于时间误差，
BDF2 最小 `dt` 点已触空间误差地板故拟合取 `dt>=0.0125` 并如实报告
全点拟合 1.912；每步外迭代收敛）：

| 格式 | dt = 0.1 / 0.05 / 0.025 / 0.0125 / 0.00625 的 L2 误差 | 拟合阶 | 门禁 |
|---|---|---|---|
| BDF1 | 8.70e-3 / 4.39e-3 / 2.20e-3 / 1.11e-3 / 5.54e-4 | **0.993** | ≈1 |
| BDF2 | 9.27e-4 / 2.13e-4 / 5.24e-5 / 1.40e-5 / 4.79e-6 | **2.016** | ≈2 |

非对称圆柱 Re=100 卡门涡街（全域非半域，`D=U=rho=1`、`mu=0.01`，
域 `x∈[-15,35], y∈[-15,15]`，阻塞比 D/30，上下对称远场；初始均匀
来流 + 圆柱下游局部横向扰动 `v=0.2*exp(-((x-1.5)^2+y^2)/0.5)` 播种
非对称尾迹；24,768 Tri3，surface/near/wake 尺寸 0.02/0.05/0.1，
最大非正交角 31.7°；BDF2 `dt=0.05`，3000 步至 `t*=150`，统计窗口
`t*∈[120,150]`，Cl 过零测周期并以 FFT 交叉核对；运行 1650 s，
外迭代 7.36/步且 3000 步全部外收敛，`CFLmax=13.48`）：

| 量 | 实测 | 门禁 |
|---|---|---|
| Strouhal `St`（Cl 上行过零，4 周期，周期 6.069±0.0004；FFT 0.1652） | **0.1648** | [0.162, 0.175] |
| 平均 `Cd`（窗口内 1.346–1.365） | **1.3551** | [1.32, 1.45] |
| `Cl` 幅值 `(max-min)/2`（峰值 0.3305） | **0.3301** | [0.30, 0.38] |
| 出口回流（34 个出口面） | 窗口及全程回流面 **0**；最大单步 `|ΔCd|=0.0011`、`|ΔCl|=0.0172`，无反灌突刺 | 无突刺 |
| 质量相对不平衡 | 2.3e-7 | — |

口径与经验（实测敏感性，如实记录）：外迭代收敛程度是脱涡频率的
主导误差源——残差 1e-5（alpha 0.7/0.3）时 `St=0.1479` 未达标，
收紧至 1e-6 后 `St=0.1648`，1e-7 续算 `St=0.1663`；而
`limiter_k` 1→5、`dt` 0.05→0.025（残差 1e-5 下）对 `St` 影响
<0.005，细化网格（44,850 单元）幅值饱和更慢。故卡门算例 case 级
设置残差 1e-6 + alpha 0.8/0.4（共享默认仍为 0.7/0.3；0.85/0.5 在
脉冲启动段停滞）。GIF 为统计窗口 31 帧涡量动画
（`figures/phase4_karman.gif`，1,667,220 B，对称截断 ±10.3）。

瞬态 MCP E2E（真实 stdio JSON-RPC，与长时卡门验证分开的缩短小算例：
全域粗网格 9,828 Tri3，BDF2 `dt=0.05` 至 `t=5`，快照间隔 0.5）：
generate_mesh(full_domain) → create 瞬态 case → start（6 条进度通知，
7.7 s 完成，状态轮询最大 5.1 ms）→ query_wall_forces（含 101 点力
时程）→ render force_history PNG 45,798 B、vorticity PNG 105,896 B
（对称截断 ±7.44 注明）、animation GIF 369,052 B/11 帧 → export
PVD 1,169 B/11 快照且引用 `snapshots/step_0100.vtu`；stdout 30 行
逐行断言合法 JSON-RPC。

工程门禁：`cargo fmt --check`、`cargo clippy --workspace --all-targets
-- -D warnings`、`cargo test --workspace`（74 个测试，含 BDF 系数、
Choi delta、PVD 结构、力时程/CFL/快照/取消等新增测试）全绿。
（MRF 于 Phase 5 落地，见下。）

**Phase 5 已验收（`v0.7.0`，2026-12-15，收官）**：旋转机械 MRF 与
2D 离心叶轮落地：

- 多区域 `cell_zones`：Gmsh `.msh` 4.1 的 2D Physical Surface 映射为
  共节点多区域（`UnstructuredMesh` 内置 zone 分区），校验全覆盖且无
  重叠（surface entity 属多个 physical surface、重复单元、physical
  surface 存在但有单元未覆盖均结构化报错；无 physical surface 的旧
  单区域网格兼容为单一 `fluid` 区）；`inspect_mesh` 返回 zones。
  `CaseDefinition`/CLI/MCP 共用 MRF 配置（`[mrf] zone_name/omega/centre/
  rotating_wall_patches`，默认值一致）。
- 绝对速度 MRF（Fluent/OpenFOAM 公式，变量全程绝对速度 `u`，动静交界面
  天然连续）：旋转区对流通量用相对通量 `F_r = rho (u - omega x r)·S_f`
  （逐侧组装，圆形交界面上与绝对通量自动一致），动量仅加科氏力源项
  `-rho (omega x u) V_P`（无额外离心力源项）；连续性/压力修正始终用
  绝对通量。非圆形旋转壁面红线：连续性用真实绝对扫掠通量
  `F_abs,w = rho (omega x r_w)·S_w`（绝不硬编码 0），动量对流相对通量
  `F_r,w = 0`；圆形壁面自动退化为 0（均有单元测试）。新增
  `RotatingWall` 边界（逐面 `u_w = omega x r_w`）与径向入流剖面
  （叶轮眼圈入口，`velocity = [u_r, u_theta]`）。稳态 MRF 完整实现；
  瞬态+MRF 为冻结转子 PIMPLE（网格固定于旋转系，复用相对通量+科氏
  源项，有冒烟测试）。
- `wall_torque` 定量正确：旋转壁剪切含圆柱曲率修正 `-mu*omega`
  （`r d(u_theta/r)/dr = du_theta/dr - u_theta/r`），`wall_force` 对
  旋转壁同修正以保持力/扭矩一致；`query_wall_torque` 入 MCP（默认
  中心取 case MRF 中心、omega 取 patch 自身旋转），叶轮 E2E 实测调用。
- `impeller` 模板完善：4/6 叶片可选（`blades`），旋转区/静止区双
  Physical Surface（`rotor`/`stator`，OCC fragment 共节点交界面），
  叶片为旋转壁面 patch `blades`，hub 眼圈入口 `inlet`、外缘出口
  `outlet`；参数 `inner_radius/blade_tip_radius/rotor_radius/
  outer_radius/blade_thickness/surface_size` 可调。

量化验收（`scripts/validate_phase5.py` 可复现，明细见
[`validation/phase5.json`](validation/phase5.json)，图
`figures/phase5_couette.png`、`figures/phase5_impeller.png`）：

Taylor-Couette（`R1=1, R2=2, omega=1, mu=0.01, rho=1`，极坐标
40×128=5,120 Quad4，残差 <1e-7；解析内壁扭矩
`-8*pi*mu/3 = -0.16755`，解析剖面 `u_theta = -r/3 + 4/(3r)`）：

| 量 | 单域（内壁旋转） | 双区域 MRF（内区旋转/外区静止，交界面 r=1.5） | 门禁 |
|---|---|---|---|
| 内壁扭矩（流体作用于壁面） | -0.16850（解析误差 0.57%） | -0.16858（解析误差 0.61%） | 双区 vs 单域差 <2.5%：实测 **0.046%** |
| 外壁扭矩 | +0.16740 | +0.16739 | — |
| `u_theta(r)` 剖面最大误差 | 1.20e-3 | 1.22e-3 | — |
| 交界面剖面跳跃 | — | 最大超额跳跃 **1.67e-5**（扣除解析径向变化后） | 无阶跃 |

2D 离心叶轮（径向直叶片，厚 0.03，眼圈半径 0.35、叶尖 0.80、
MRF 交界面 0.85、外缘 1.0；`rho=1, mu=0.01, omega=2`，
`Re_omega = rho*omega*R_tip^2/mu = 128`；眼圈径向入流
`u_r=+0.25, u_theta=0`，外缘压力出口 `p=0`；网格由真实 MCP
`generate_mesh(impeller)` 生成，surface_size=0.022，残差 <1e-6。
口径：`Δp_total` 为进出口质量加权总压（`p+rho|u|^2/2`）之差，
`Tz` 为叶片作用于流体的扭矩（`=-wall_torque` 流体作用于叶片，
含 `-mu*omega` 修正），`P = omega*Tz`，`η = Q*Δp_total/P`）：

| 量 | 6 叶片（主验证） | 4 叶片（趋势） |
|---|---|---|
| 网格 / zones | 8,883 Tri3（rotor 6,081 / stator 2,802） | 8,807 Tri3（rotor 5,995 / stator 2,812） |
| 迭代 / 残差 | 2,637 / 9.9e-7 | 1,418 / 9.9e-7 |
| 流量 Q（入=出） | 0.5046 | 0.5196 |
| 质量相对不平衡 | 4.9e-9 | 6.0e-9 |
| 总压入口 / 出口 | -1.217 / +0.861 | -0.620 / +0.764 |
| `Δp_total` | **2.078** | 1.384 |
| `Tz`（叶片→流体）/ 轴功率 P | 1.024 / 2.048 | 0.878 / 1.757 |
| 效率 `η` | **0.512** | 0.409 |
| 叶片压力面 / 吸力面平均静压 | -0.556 / -1.206（压>吸 ✓） | +0.140 / -0.723（压>吸 ✓） |
| 出口回流面占比 | 0.30 | 0.62 |

趋势正确：6 叶片总压升与效率均高于 4 叶片。出口回流面占比如实
报告：定子环区短（0.85→1.0）且无蜗壳，尾迹扇区在均匀压力出口上
出现局部回流，`inletOutlet` 稳定化保证求解稳定与质量守恒
（相对不平衡 ~1e-8）。

叶轮 MRF MCP E2E（真实 stdio JSON-RPC，粗网格 2,064 Tri3，
rotor 1,439 / stator 625）：generate_mesh(impeller) → inspect_mesh
（zones 齐备）→ create MRF case → start（29 条进度通知，1.7 s
完成）→ query_wall_torque（流体作用于叶片扭矩 -0.9712 <0，符号
合理）→ query_wall_forces → render velocity PNG 134,182 B →
export VTU 340,798 B；stdout 44 行逐行断言合法 JSON-RPC；
server version 0.7.0。

工程门禁：`cargo fmt --check`、`cargo clippy --workspace
--all-targets -- -D warnings`、`cargo test --workspace` 全绿
（83 个测试；新增 zone 校验、相对通量/科氏源项、
扫掠通量、双区 Couette 扭矩、瞬态 MRF 等测试）。

**Phase 6 已验收（`v0.7.1`，2026-12-16）**：开源展示与基础能力补全：

- README 首页成果图（卡门涡街 GIF、叶轮、圆柱）+ 核心特性速览 + MCP 闭环示例（见上）。
- MCP 新增 `compare_cases(case_ids)`（工具 13→14）：横向汇总网格规模、收敛状态、
  迭代/耗时、Cd/Cl/St（瞬态力时程二分窗口过零测频）、叶轮 Q/Δp_total/Tz/P/η、
  出口回流占比、质量不平衡与各 patch 流量；不适用指标为 `null` 并注明口径，
  未知 id/空列表结构化报错，未完成算例报告状态 + null 指标。
- Gmsh `.msh` 4.1 **二进制**解析（`cfd-io/src/mesh.rs`）：file-type=1、endianness
  校验、size_t 头（data-size 4/8）、二进制 Entities/Nodes/Elements 块，
  与 ASCII 同等 Physical/entity/zone 校验；截断/坏 endian/荒谬计数结构化报错。
- **多入口独立剖面**：求解器 per-patch inlet profile（`attach_inlet_profiles`），
  每 inlet patch 各自速度/剖面（均匀/抛物线/径向），移除单 distinct 入口限制；
  CLI/MCP 共用同一路径，旧单入口 `case.toml` 向后兼容。

量化验收（`scripts/validate_phase6.py` 真实 stdio JSON-RPC E2E，明细见
[`validation/phase6.json`](validation/phase6.json)）：

| 项 | 实测 |
|---|---|
| 二进制 vs ASCII（真实 Gmsh 重写圆柱网格 7,586 Tri3） | cells/nodes/faces/patches/zones 全等，总面积差 <1e-9 |
| compare 圆柱 Re=20 / Re=40（半域 ×2） | Cd=2.0837 / 1.5542（Phase 2 门禁内），回流 0，质量不平衡 ≤5.7e-10，St/η 为 null（稳态/非 MRF） |
| compare 叶轮 6 / 4 叶片（粗网格 MRF） | Q=0.504/0.519，Δp_total=2.065/1.378，Tz=0.993/0.865，η=0.524/0.414 |
| 双入口（西抛物线均速 1.2 + 北抛物线均速 0.3） | Q_west=1.2015、Q_north=0.6002、比值 2.0019、Q_out=1.8017，质量不平衡 2.2e-10 |

工程门禁：fmt/clippy `-D warnings`/test 全绿（90 个测试，基线 83 + 新增 7）。

**Phase 7 已验收（`v0.8.0`，2026-12-16）**：求解器性能与时间积分升级：

- **rayon 多核并行**（`cfd-core/src/parallel.rs`）：每求解建一个专用线程池
  （热循环不建池、不分配）；并行化 CSR SpMV、LSQ 梯度（三场融合 + 模板扁平化）、
  Venkatakrishnan 限制器、Rhie-Chow 通量/通量修正、残差与内积归约
  （固定分块、与线程数无关的确定性求和）、BiCGSTAB/PCG 向量运算；
  粗分块（4096–8192 行/任务）避免 fork/join 开销。线程数
  `num_threads`（CaseDefinition/MCP）或环境变量 `OPENFLOW_THREADS`，
  默认 `min(可用核, 2)`（实测访存型算子 2 线程优于 4 线程，见下表）；
  <4096 单元自动串行。逐元素算子与串行逐位一致，归约仅浮点重结合差异
  （单元测试断言）。IC(0) 前代/回代与矩阵面散射组装仍串行（占比见下）。
- **平滑聚合 AMG**（`cfd-core/src/linalg.rs`）：强连接贪心聚合（上限 9 行）+
  平滑延拓 `P=(I-ωD⁻¹A)P_tent`（ω=4/(3ρ(D⁻¹A))，幂迭代估 ρ）+ Galerkin
  粗算子 `A_c=PᵀAP`（小元对称过滤控制三角网格粗算子稠密化）、多层 V-cycle
  （1 前/1 后加权 Jacobi 平滑 ω=0.8、最粗层 ≤200 行稠密 Cholesky 直接解），
  预条件器对称正定（单元测试断言对称性/正定性）。层级每 500 次压力求解
  重建一次并复用（矩阵仅经 Rhie-Chow `d_cell` 缓慢漂移，陈旧层级只影响
  PCG 迭代数）；构建成本与内存随结果报告（`amg_builds/amg_build_seconds/
  amg_levels/amg_memory_bytes`）。`pressure_preconditioner` 默认 `auto`：
  <8k 单元 IC(0)、≥8k AMG（实测拐点），`ic0/amg/jacobi` 可强制切换。
- **自适应时间步**：`adaptive_dt/target_cfl/min_dt/max_dt/max_growth_factor`
  （CaseDefinition/CLI/MCP 全通路）；严格变步长 BDF2 系数
  `r=dt_n/dt_{n-1}`，`α0=(1+2r)/(1+r)`，`α1=-(1+r)`，`α2=r²/(1+r)`
  （绝不套等步长 (3,-4,1)/2）；Choi Rhie-Chow 时间项以同一组
  `(b1,b2)` 权重作用于旧通量增量（与 BDF2 时间离散一致的推广）；
  CFL 控制器 `dt←dt·clamp(target/cfl, 1/g, g)` 并钳制 `[min_dt,max_dt]`，
  末步截断精确到达 `end_time`；摘要输出 dt/CFL 时程。固定 dt 路径不变。

量化验收（`scripts/validate_phase7.py`，明细见
[`validation/phase7.json`](validation/phase7.json)，图
`figures/phase7_speedup.png`；本机 4 vCPU，release，稳态固定外迭代、
3 次重复取中位数；基线 = 当前代码 IC(0)+单线程，复现 v0.7.1 算法）：

| 算例（单元） | IC0 1t | IC0 2t | AMG 1t | AMG 2t | AMG 4t | auto（默认） |
|---|---|---|---|---|---|---|
| 方腔 128×128（16,384，200 外迭代） | 6.67 s | 5.48 s | 3.08 s | 2.52 s | 3.71 s | **2.52 s（2.65×）** |
| 圆柱（24,768 Tri3，100 外迭代） | 9.92 s | 8.73 s | 4.69 s | 4.11 s | 5.02 s | **3.95 s（2.51×）** |
| 圆柱加密（81,648 Tri3，50 外迭代） | 18.99 s | 15.73 s | 9.48 s | 7.58 s | 8.96 s | **7.56 s（2.51×）** |

- 大网格综合提速 **2.51×**（门禁 ≥2.5×，刚达标，如实标注裕量小）；
  压力内迭代 81k 圆柱 3728→306（12.2×），AMG 层级 6 层/29.9 MB/
  构建 0.53 s（50 外迭代内仅构建 1 次）；峰值 RSS 123→202 MB。
  方腔 128×128 收敛到 1e-6（1695 外迭代）：IC0 1t 94.8 s → auto 21.6 s（4.40×）。
- 瓶颈分析：算子访存型，4 线程在所有规模均不如 2 线程（共享 vCPU/内存带宽）；
  串行面散射组装与动量 BiCGSTAB（Jacobi 预条件）成为 AMG 后主要占比。
- 变步长 BDF2 启动 Couette（ny=320，交替比值序列 ×1.3/×0.85/×1.25/×0.9/
  ×1.15/×0.8，base dt 0.04→0.005）：L2 误差 2.41e-4→5.45e-6，
  拟合阶 **2.068**。
- 自适应 dt 圆柱 Re=100（target_cfl=8，t∈[0,10]）：160 步
  （固定 dt=0.05 需 200 步），dt∈[0.0347,0.0695]，
  步 20 后 CFL 均值 7.97、范围 [6.20,8.00]，精确到达 t=10，出口回流 0。
- Phase 4 卡门全量回归（t*=150，3000 步，默认 auto，AMG+多线程）：
  St=0.1648、平均 Cd=1.3552、Cl 幅值 0.3304（Phase 4：0.1648/1.3551/0.3301），
  出口回流 0，耗时 1076 s（Phase 4 约 1650 s，含并行运行其它任务的争用）。

工程门禁：fmt/clippy `-D warnings`/test 全绿（100 个测试，基线 90 + 新增 10）；
Phase 6 E2E 回归全过（Cd/η/双入口比值与 v0.7.1 一致，stdout 302 行纯 JSON-RPC）。

**Phase 8 已验收（`v0.8.5`，2026-12-16）**：离心叶轮工程化与自动 Q-H-η 性能曲线：

- **后弯叶片模板**（`generate_mesh impeller`）：对数螺旋族厚叶片，局部叶片角
  β(r)（自切向计量）从眼圈 β1=max(75°,β2) 渐变到叶尖出口角
  `blade_outlet_angle_deg` β2，`r·dθ/dr=-cotβ`（后弯）；**默认 β2=40°**
  （离心泵后弯叶片常用 20–50° 区间中段，兼顾压头与效率曲线平坦度）；
  β2=90° 时 β≡90° 精确退化为 Phase 5 径向直叶片，
  `backward_curved=false` 等价 β2=90°，旧参数/旧算例向后兼容。
  加长无叶扩压段：`outer_radius` 可设 1.5–1.8（模板能力，见下方实测说明）；
  rotor/stator 双区、叶片旋转壁、眼圈入口/外缘出口保持不变。
  几何校验结构化报错：半径序 `0<ri<r_tip<r_int<ro`、β2∈[10°,90°]、
  叶片数 [1,64]、厚度须小于眼圈节距等，Rust 侧与 Gmsh 脚本双重校验。
- **`run_parameter_sweep`**（MCP 工具 14→15）：基础算例模板 + 参数列表，
  支持 `inlet_radial_velocity`/`omega`（固定网格）与
  `blades`/`blade_outlet_angle_deg`（逐点重生成网格）；按给定顺序逐点
  创建并求解多 case_id，返回完整工况表（case_id、参数、状态、Q、
  Δp_total、Tz、P、η、残差、质量不平衡、出口回流占比、耗时）与 BEP；
  失败点结构化标注（`state="failed"` + error）不中断整批；
  每点完成推送 `notifications/progress`；`cancel_simulation` 取消当前点后
  其余点标记 `cancelled` 不再求解。固定网格 sweep 采用最近已完成工况
  warm-start 延拓（`warm_start`/`warm_start_from` 逐行报告，核心
  `InitialField` 通路；几何 sweep 恒冷启动）。
- **`performance_curve` 出图**（`render_case_result` 新增 kind）：
  双轴泵特性曲线 Δp_total(Q)、P(Q)（左轴）与 η(Q)（右轴），
  BEP 星标 + 竖线 + 注记；数据来自 sweep/compare 真实结果，
  缺泵指标的算例结构化报错不静默跳过。
- **求解器小项**：稳态伪瞬态延拓 `pseudo_transient_cfl`（局部时间步进，
  默认关、报告残差仍为真实稳态残差）、`momentum_inner_tolerance` /
  `non_orthogonal_correctors` 算例层可调（默认不变）。

量化验收（`scripts/validate_phase8.py` 真实 stdio JSON-RPC E2E，明细见
[`validation/phase8.json`](validation/phase8.json)，图
`figures/phase8_performance_curve.png`）：后弯 6 叶片 β2=40°、
ri=0.35、r_tip=0.80、r_int=0.85、**outer_radius=1.3**
（=1.625·r_tip，扩压段长 tip→出口 0.20→0.50，为 Phase 5 的 2.5 倍）、
surface_size=0.035、8,149 单元（rotor 4,321 / stator 3,828）、
ρ=1、μ=0.01、ω=2、Re_ω=128。执行顺序设计点优先向外延拓
（u_r=0.25→0.40→0.55→0.70→0.90→0.15→0.08），下表按流量低→高：

| u_r | Q | Δp_total | Tz | P | η | 迭代 | 残差 | 质量不平衡 | 出口回流 |
|---|---|---|---|---|---|---|---|---|---|
| 0.08 | 0.1609 | 2.4180 | 0.5682 | 1.1365 | 0.3423 | 1039 | 9.98e-07 | 1.7e-10 | 0.000 |
| 0.15 | 0.3016 | 2.2378 | 0.7152 | 1.4304 | 0.4719 | 685 | 9.98e-07 | 1.8e-10 | 0.000 |
| 0.25 | 0.5027 | 2.0742 | 0.9174 | 1.8348 | 0.5684 | 2209 | 9.92e-07 | 2.8e-11 | 0.000 |
| 0.40 | 0.8044 | 1.8404 | 1.1938 | 2.3876 | 0.6200 | 426 | 9.97e-07 | 1.3e-10 | 0.000 |
| 0.55 | 1.1060 | 1.5413 | 1.4053 | 2.8106 | 0.6065 | 457 | 9.93e-07 | 1.8e-10 | 0.000 |
| 0.70 | 1.4077 | 1.1542 | 1.5075 | 3.0150 | 0.5389 | 527 | 9.92e-07 | 1.5e-10 | 0.000 |
| 0.90 | 1.8099 | 0.6581 | 1.5153 | 3.0305 | 0.3930 | 555 | 9.95e-07 | 1.2e-10 | 0.000 |

- 全工况残差 <1e-6、质量相对不平衡 ≤1.9e-10、**出口回流全工况为 0**
  （设计点 u_r=0.25：Phase 5 径向直叶片+短扩压段 30% → **0%**）。
- Δp_total(Q) 单调下降 2.418→0.658；η(Q) 先升后降，
  **BEP：Q=0.804、η=0.620、Δp_total=1.840**（u_r=0.40，内峰清晰）。
- 设计点对比：后弯+加长扩压 η=0.568 vs Phase 5 径向 η=0.512
  （同网格密度径向回归实测 η=0.518、回流 0.292，见下）。
- **长扩压段实测说明（如实）**：模板支持 `outer_radius` 1.5–1.8；
  设计点实测 outer=1.55/1.6/1.7 时回流同为 0、η≈0.556–0.561，
  但稳态 SIMPLE 残差在 ~3–8e-5 平台振荡（扩压段尾迹混合极限环；
  限制器/内迭代容差/预条件器/松弛因子/伪瞬态均已实测不能消除，
  指标本身稳定）。验收 sweep 因此采用 outer=1.3（每点严格收敛
  <1e-6）；更长扩压段的严格稳态收敛留待后续（瞬态时均或
  扩压段网格分级）。简易蜗壳原型亦已实测（收敛快、回流 0，
  但本 2D 口径下 η 仅 ~0.11–0.12，未采用）。
- 失败点语义 E2E：blades sweep [6.5, 6] → 状态 [failed, completed]，
  失败点带结构化 error、有效点正常求解；sweep 进度通知 7 条；
  compare_cases 与 sweep 表 η 逐点一致；stdout 逐行合法 JSON-RPC。
- Phase 5 径向回归（β2=90°、outer=1.0、u_r=0.25、5,644 单元）：
  η=0.518、Δp_total=2.065、回流 0.292、残差 <1e-6，
  与 Phase 5（η=0.512、回流 0.30，网格更细）一致；
  `scripts/validate_phase5.py` 已显式钉住 β2=90° 保持回归口径。

工程门禁：fmt/clippy `-D warnings`/test 全绿（106 个测试，基线 100 + 新增 6：
几何校验、sweep 汇总/失败点、performance_curve 数据组装、warm-start、
伪瞬态等）。


**Phase 9 已验收（`v0.9.0`，2026-12-16）**：Menter k-ω SST 湍流模型落地于
`crates/cfd-core/src/turbulence.rs`（独立子模块，cfd-core 零 I/O 不变；
层流为默认路径，`turbulence_model = "laminar"` 时与 Phase 1–8 逐位一致）：

- k/ω 输运方程分离式求解（复用面质量通量、迎风隐式对流 + 限制二阶延迟修正、
  过松弛非正交扩散；扩散系数 μ+σk·μt / μ+σω·μt，σ 由 F1 混合）；
  壁面距离 dw 为到最近壁面面（固壁/旋转壁/MRF 旋转壁 patch）的精确
  点-线段距离，O(n_cells × n_wall_faces) 预计算一次并复用（rayon 并行）；
  混合函数 F1/F2、交叉扩散 CDkω（Menter 定义下限裁剪 1e-20，且源项按
  CD∝1/ω 做 Patankar 隐式线性化——显式处理在近壁启动阶段无条件不稳定，
  实测后固化）、Bradshaw 限制器 νt=a1·k/max(a1·ω, S·F2)、
  产生限制器 Pk=min(μt·S², 10β*ρkω)；正定性：破坏项隐式入主对角、
  k/ω 下界裁剪、延迟修正面值非负裁剪。标量残差按局部场量级归一化
  （OpenFOAM 口径）。
- 自动壁面处理：Spalding 壁面律统一求解摩擦速度 uτ；
  y+<5 低 Re 区 ωw=6ν/(β1·y1²)，y+∈[30,300] 平滑过渡到对数律壁面函数
  （ωw=√(ωvis²+ωlog²)）；壁面动量扩散用有效粘度使 τw=ρ·uτ²，
  后处理壁面力/扭矩同步采用壁面函数剪切（`wall_force_turbulent` /
  `wall_torque_turbulent`，含 −μω 曲率修正）；后处理输出壁面 y+
  min/mean/max（面积加权均值）。
- 配置/CLI/MCP 全通路：`turbulence_model = "laminar"|"k_omega_sst"`、
  `turbulence_intensity`（默认 0.05）、`turbulent_viscosity_ratio`
  （默认 10），CLI 与 MCP 共用 `CaseDefinition`；VTU/VTK 新增
  k/omega/nut 单元场；`render_case_result` 新增 `nut`（μt/μ 云图）与
  `yplus`（壁面 y+ 散点诊断）kind，层流算例结构化报错；
  compare_cases/summary 含 y+ 统计、μt/μ max/mean、k/ω 残差；
  sweep warm-start 同步携带 k/ω 场（否则湍流再发展路径依赖，实测后修复）。
  瞬态 PIMPLE + SST 已实现（标量方程含与动量相同的 BDF 时间项）。

量化验收（`scripts/validate_phase9.py` 真实 stdio JSON-RPC E2E，明细见
[`validation/phase9.json`](validation/phase9.json)，图 `figures/phase9_*.png`；
stdout 逐行合法 JSON-RPC，180 帧）：

**A. 零压力梯度平板湍流边界层**：域 x∈[0,2]、高 0.25（顶部 symmetry，
零压力梯度），U=1、ρ=1、μ=1e-6，Re_L=2e6；结构化四边形网格
160×68=10,880 单元，壁面法向增长率 1.10、首层高 ≈3.8e-5；
入口 I=0.001、μt/μ=10（低强度入口避免自由流湍流衰减污染，
边界层靠 SST 产生项自发展）；壁面 y+ min/mean/max = 0.79/0.86/1.69
（低 Re 解析）；1200 步，整体残差 6.3e-6（k 残差平台，指标已静止），
出口回流 0。局部 Cf(x) 对 White/Schoenherr 关联式
Cf=[2·log10(Re_x)−0.65]^−2.3，对比站位 x∈[0.5,1.95]（116 站，
剔除 x<0.5 的入口/转捩发展段）：**平均误差 +1.64%、最大 3.10%、
RMS 1.87%**（门禁 ≤10%）。x≈0.994 处 u+(y+) 剖面：粘性底层贴合
u+=y+；对数区 y+∈[50,200] 拟合斜率 2.97（理论 1/κ=2.44）、
截距 2.13（理论 5.0），与对数律平均偏差 −0.38、最大 0.72
（如实记录：Cf 达标但对数区斜率偏陡，νt 在对数区偏低约 20%）。

**B. 高雷诺数叶轮**：Phase 8 后弯 6 叶片（β2=40°、outer_radius=1.3）
+ SST，ρ=1、ω=2、μ=6.4e-5，Re_ω=ρωR_tip²/μ=2e4；
网格 surface_size=0.035、8,149 单元（与 Phase 8 同网格）；
入口 I=0.05、μt/μ=10；6 个流量点 sweep（设计点优先、warm-start 延拓，
含 k/ω 场），每点固定 3000 步、残差目标 1e-6：

| u_r | Q | Δp_total | Tz | P | η | 残差 | 质量不平衡 | 出口回流 | y+ mean/max | μt/μ max |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.503 | 1.667 | 0.672 | 1.345 | 0.623 | 1.6e-2 | 1.1e-5 | 0.230 | 5.4/13.7 | 897 |
| 0.40 | 0.804 | 1.560 | 0.844 | 1.687 | 0.744 | 4.5e-2 | 1.7e-6 | 0.150 | 6.3/17.8 | 6750 |
| 0.55 | 1.106 | 1.218 | 0.914 | 1.827 | 0.737 | 7.8e-3 | 1.2e-7 | 0.000 | 7.3/17.5 | 1510 |
| 0.70 | 1.408 | 0.911 | 0.783 | 1.567 | 0.818 | 3.3e-3 | 1.2e-6 | 0.118 | 8.7/19.3 | 4088 |
| 0.90 | 1.810 | 0.907 | 0.966 | 1.933 | 0.849 | 2.2e-4 | 1.1e-8 | 0.000 | 10.7/20.5 | 14810 |
| 1.10 | 2.212 | 0.821 | 1.092 | 2.184 | 0.831 | 5.3e-2 | 9.6e-8 | 0.000 | 11.8/21.4 | 103983 |

Δp_total(Q) 单调下降、η∈(0,1)、**BEP 内峰 Q=1.810、η=0.849**。
与层流 Phase 8（Re_ω=128）对比：同流量下 Δp 与轴功率均显著降低
（设计点 Δp 1.667 vs 2.074、P 1.345 vs 1.835）、η 升高且 BEP
向大流量移动（Q 0.804→1.810），符合高 Re 摩擦损失占比下降的物理趋势。
**收敛口径（如实）**：高 Re SST+MRF 分离式迭代残差在
2e-4–5e-2 平台振荡（扩压段分离/回流极限环，低流量点出口回流
15–23%），未达到 1e-6 严格收敛；上表为固定 3000 步预算的实测值，
η(Q) 存在 ±0.01 量级非单调抖动（如 u_r=0.40→0.55 的 0.744→0.737、
轴功率 u_r=0.70 处下凹），μt/μ max 在个别工况出现尖峰。
严格稳态收敛（耦合求解/瞬态时均）留待后续阶段；指标的物理自洽性
（Δp 下降、η 内峰、质量不平衡 ≤1.1e-5）已逐点校验。

**C/D. E2E 与回归**：湍流 MCP 全链路（custom_geo 平板 + impeller
generate/create SST → start → query_wall_forces/torque →
render nut/yplus → export VTU 含 k/omega/nut 且 k/ω 严格正）通过；
层流回归抽查：Phase 8 设计点（层流、Re_ω=128、同网格）复现
η=0.568、Δp=2.074、残差 9.9e-7、回流 0，与 Phase 8 逐项一致；
全量测试含 Phase 1–8 基准（Ghia、圆柱、卡门涡街、MRF 等）。

工程门禁：fmt/clippy `-D warnings`/test 全绿（115 个测试，
基线 106 + 新增 9：SST 系数/混合函数/壁面距离/正定性/y+/壁面律/
VTU 湍流场等）。


**Phase 10 精修与 v1.0.0 正式发布（2026-12-16）**：SST 审计修复、
湍流分离基准、边界层网格、URANS 时均与 BVH 壁面距离。
量化验收 `scripts/validate_phase10.py`（真实 stdio JSON-RPC E2E，
明细 [`validation/phase10.json`](validation/phase10.json)，
代表图 `figures/phase10_flatplate_cf.png`、
`figures/phase10_flatplate_uplus.png`、
`figures/phase10_backstep_cf.png`、
`figures/phase10_urans_performance_curve.png`、
`figures/phase10_impeller_nut.png`、
`figures/phase10_impeller_yplus.png`）原 15 项门禁通过 12 项；
**平板对数律斜率、URANS 深度小流量 Δp 严格单调与半窗统计收敛
3 项未达原门禁**。经用户裁决（方案 A）接受修订验收口径正式发布
v1.0.0：不改标准 SST 系数凑对数律斜率、不为深度小流量点额外
硬磨算力，3 项差距如实写入下方说明与已知限制，实测数据不改。

- **μt/μ 尖峰根因（已修复）**：k/ω 标量对流此前在 MRF 旋转区使用
  绝对通量、且旋转壁面保留扫掠通量源项 −F_abs,w·ωw，与动量的
  相对通量公式不一致，导致叶片通道内 ω 塌陷至下限、
  νt=k/ω 尖峰（Phase 9 u_r=1.10 时 μt/μ=103,983）。
  修复为与动量一致的相对通量（旋转壁面相对通量严格为零）；
  同时 ω 产生项改 SST-2003 形式 γ·P̃k/(ρνt)、γ1=5/9
  （Menter-Kuntz-Langtry 2003；原 α(ω/k)P̃k 形式仅在
  Bradshaw 限制器未激活时等价）。修复后全工况 μt/μ max ≤139
  （稳态）/≤128（URANS 时均），u_r=1.10 稳态 347 步收敛至
  残差 9.8e-7（Phase 9 为 3000 步平台 5.3e-2）。
- **对数律斜率审计（未达门禁）**：逐项核查 S=√(2SijSij) 与
  Pk=μtS² 系数、Bradshaw 限制器（对数区未激活，
  a1ω/S≈1.01）、首层 ω1 约束 vs 壁面 Dirichlet（钉住 ω1 /
  壁面扩散系数实验均无影响）、CDkω 与 F1/F2（对数区 F1=F2=1）
  均无误，SST 标准系数未改。平板同 Phase 9 口径复跑：
  Cf 平均误差 **−0.52%**、最大 2.33%（门禁 ≤5% 通过），
  但对数区 y+∈[50,200] 拟合斜率 **3.02**（理论 2.44）、
  截距 2.04（理论 5.0），未达 2.44±0.15。
  判别实验（长板 L=8 多站位斜率 2.97→2.79、高 Re_L=1e7 斜率
  2.78、平衡槽道斜率 3.04、1D 常应力离散平衡模型斜率 2.75、
  网格增长率/首层高度/入口强度/域高/迭代数敏感性均不改变
  结论）表明：SST 内层解在该 y+ 窗口内 νt/(κuτy)=0.76–0.92、
  渐近对数律斜率自下方缓慢逼近，叠加 Re_x=1e6 边界层历史
  效应后斜率约 3.0；这是模型内层渐近行为而非实现错误，
  在不改标准系数/不粉饰的前提下该门禁不可达。
- **湍流后台阶（新增基准）**：Driver & Seegmiller (1985)
  口径，扩张比 9/8、Re_H=UH/ν=36,000、上游发展段 60H、
  下游 45H、结构化四边形 32,800 单元、下壁首层 y+ 均值 0.54。
  再附着 **xr/H=5.97**，实验 6.26±0.10（NASA Turbulence
  Modeling Resource 汇总），偏差 **−4.6%**；入口边界层
  δ99/H=0.84、Re_θ=3,770（实验 δ/H≈1.5、Re_θ≈5,000，
  入口边界层偏薄是再附着偏短的可能原因）；残差 2.1e-5，
  μt/μ max=460，出口回流 0。Cf(x/H) 曲线见
  `figures/phase10_backstep_cf.png`。
- **边界层网格参数**：`generate_mesh(impeller)` 新增可选
  `boundary_layer_first_height/ratio/layers`（默认关、向后兼容；
  Gmsh BoundaryLayer 字段，叶片根部与眼圈交界段排除以避免
  退化单元）。first_height=0.0016、ratio=1.2、layers=12 时
  9,157 单元（Quad4 2,832 + Tri3 6,325），叶片 y+ mean
  1.05–2.10（u_r=0.25–1.30）、max ≤14.3，不再全堆缓冲层
  5–21，与自动壁面处理低 Re 解析口径一致。
- **URANS 时均**：瞬态 PIMPLE+SST+MRF 新增 `time_average_start`
  （CaseDefinition/CLI/MCP 全通路，步重叠加权、前后半窗均值、
  summary/compare 可见窗口/样本数/半窗指标；快照 .vtu 同步写
  k/omega/nut；`start_simulation` 新增 `warm_start_from`）。
  高 Re 叶轮 7 个流量点（dt=0.01；低流量 u_r≤0.4 分离工况
  end=8、时均窗 [4,8]，其余 end=3、窗 [1.5,3]；每点由同工况
  稳态解 warm-start；步内残差目标 1e-6、每步至多 40 外迭代）：

  | u_r | Q | Δp_total | Tz | P | η | 半窗 η | 回流时均 | μt/μ max |
  |---|---|---|---|---|---|---|---|---|
  | 0.25 | 0.503 | 1.552 | 0.727 | 1.453 | 0.537 | 0.526/0.554 | 0.420 | 128 |
  | 0.40 | 0.804 | 1.553 | 0.892 | 1.783 | 0.701 | 0.699/0.707 | 0.129 | 78 |
  | 0.55 | 1.106 | 1.155 | 0.891 | 1.781 | 0.717 | 0.715/0.720 | 0.000 | 43 |
  | 0.70 | 1.408 | 0.892 | 0.862 | 1.724 | 0.728 | 0.730/0.726 | 0.254 | 47 |
  | 0.90 | 1.810 | 0.784 | 0.948 | 1.897 | 0.748 | 0.748/0.747 | 0.062 | 43 |
  | 1.10 | 2.212 | 0.682 | 1.007 | 2.015 | 0.749 | 0.750/0.749 | 0.000 | 36 |
  | 1.30 | 2.614 | 0.594 | 1.039 | 2.079 | 0.748 | 0.747/0.748 | 0.000 | 28 |

  η(Q) 平滑单峰（BEP Q=2.212、η=0.749）、质量不平衡 ≤6.2e-10、
  无 μt/μ 尖峰；与 Phase 9 稳态平台结果相比 η 整体下移约
  0.08–0.10（尖峰修复 + 边界层网格 + 时均口径）。
  **未达项（如实）**：低流量两点 Δp 时均 1.552 vs 1.553
  （差 0.001，扬程曲线低流量段基本走平），严格单调门禁未过；
  u_r=0.25 半窗 η 差 0.027（>0.02），统计窗仍偏短；
  低流量两点步内残差目标 1e-6 未达成（800 步均触 40 外迭代
  上限，末步残差约 6e-6），其余点步内收敛率 ≥96%。
- **BVH 壁面距离**：壁面距离预计算升级为 BVH 空间索引
  （中位分裂、AABB 分支定界、精确最近线段距离），与暴力法
  逐位一致（单元测试含退化/重复线段，误差 0 < 1e-12）；
  大规模基准（`wall_distance_bench` example）：
  1k 段×100k 点加速 6.6×、10k×100k 加速 13.2×、
  50k×20k 加速 18.0×，索引内存 48KB–2.6MB。
- 回归：层流 Phase 8 设计点 η=0.5684、Δp=2.0742、残差
  9.9e-7、回流 0；fmt/clippy `-D warnings`/test 全绿
  （119 个测试，基线 115 + 新增 4）。


## 已知限制（v1.0.0）

- 2D、不可压、单相；湍流为 Menter k-ω SST（无转捩模型、无曲率/旋转
  修正、无空化、无 3D/轴向效应；叶轮眼圈入流以 2D 径向入流等效，
  无轮盖摩擦）。Phase 10 修复 MRF 标量通量后 μt/μ 尖峰清零、
  高流量点稳态/URANS 步内可达 1e-6；低流量分离工况稳态残差
  平台约 1e-2、URANS 步内残差约 6e-6，扬程曲线低流量段走平
  （Δp 时均严格单调未达成），u_r=0.25 统计窗半窗 η 差 0.027。
  平板对数区 u+ 斜率 3.02 vs 理论 2.44（Cf 平均误差 −0.52%
  达标；审计结论为 SST 内层渐近行为 + 边界层历史效应，
  见 Phase 10 说明）。自动壁面处理在粗网格（首层 y+>~10）
  精度显著下降（平板 NY=44/y+≈10 时 Cf 误差 +45% 实测），
  高 Re 算例应使用边界层加密使 y+ mean ≲2。
- MRF 为单旋转区 + 共节点交界面（无滑移网格/非协调插值）；
  瞬态+MRF 为冻结转子（旋转系固定网格），非真实转子扫掠。
- 叶轮为后弯叶片（默认 β2=40°，β2=90° 为径向直叶片）+ 无叶扩压段
  （无蜗壳/导叶；简易蜗壳原型实测效率低未采用，见 Phase 8 说明）；
  验收几何（outer_radius=1.3）全工况出口回流为 0，但
  outer_radius≥1.5 时稳态残差平台 ~3–8e-5（指标稳定、回流 0），
  严格 <1e-6 收敛尚未达成；效率为该 2D 模型口径下的数值，
  不与真实泵效率直接对比。
- Gmsh 输入为 `.msh` 4.1 ASCII/二进制（Tri3/Quad4/Line2，小端）；
  其它单元类型/大端二进制结构化报错。
- 结构化方腔求解器仅作内部回归基准，工程特性只在非结构化路径。
- 并行加速受内存带宽限制：SpMV/梯度等算子为访存型，本机（4 vCPU 共享）
  2 线程最优、4 线程反而不如 2 线程；默认线程上限 2，可用 `num_threads`
  按机器实测调整。矩阵组装（面散射）与 IC(0) 三角求解仍串行。
- AMG 层级内存约为细网格算子的数倍（见 Phase 7 表），小网格默认仍用 IC(0)。
- 自适应 dt 的 CFL 反馈为上一步实测值（显式控制器），增长/收缩均限幅
  `max_growth_factor`；末步截断精确到达 `end_time`。
