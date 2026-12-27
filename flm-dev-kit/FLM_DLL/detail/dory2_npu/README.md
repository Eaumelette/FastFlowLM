# dory2_npu (work in progress)

Engine FLM_DLL pour Dory 2.0 (NVIDIA-Nemotron-Labs-Dory2.0-4B, boucle 14+24xK+14).

## État
- `include/models/dory2/dory2_npu.hpp` : interface publique (`dory2_npu : causal_lm`).
- `detail/dory2_npu/dory2_model_def.hpp` : géométrie + pattern + helpers de noms Q4NX.
- Le cœur de calcul hôte existe et est validé hors FLM_DLL :
  `dory2-flm/src/engine_cpp/dory2_cpu.cpp` (C++17 + OpenMP, lit `model.q4nx`, Paris −0,3062 vs réf −0,3069).
- Reste à faire :
  1. `dory2_npu_detail.hpp` + `dory2_npu.cpp` : `Impl` host (Q4NX de FLM_DLL chargé dans des
     buffers, ou `detail/q4nx/q4_npu_eXpress.cpp`), préfill + decode incrémental
     (KV cache par couche virtuelle, états GDP+conv par couche et par boucle).
  2. `dory2_npu_sequence.cpp` (plus tard), `Makefile`/`CMakeLists.txt` (copier `lfm3_npu`),
     `build_dory2.sh`, entrée `src/AutoModel`, `model_list.json`.
  3. NPU : matmuls/attention via xclbins existants (`dequant_mm`, `generic_prefill_attention`
     DH=128 GQA 1:3), GDP/boucle sur host, puis kernels custom.

Spec complète : `dory2-flm/docs/SPEC_Q4NX_DORY2.md`, plan : `dory2-flm/docs/ENGINE_PLAN.md`.
