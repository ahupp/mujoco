// Copyright 2026 Sketchfield contributors. Licensed under Apache-2.0.
// Synchronous, module-local SDF callbacks. Handles are owned by the JS worker;
// mjData holds only an immutable numeric handle, never a borrowed JS pointer.
#include <cmath>
#include <memory>
#include "../plugin/sdf/field_surface.h"
#include <cstdlib>
#include <cstring>
#include <emscripten.h>
#include <emscripten/bind.h>
#include <mujoco/mujoco.h>

EM_JS(double, SketchfieldDistance, (int field, double x, double y, double z), {
  return Module.sketchfieldDistance(field, x, y, z);
});
EM_JS(void, SketchfieldGradient, (int field, double x, double y, double z, double* out), {
  const value = Module.sketchfieldGradient(field, x, y, z);
  HEAPF64[out / 8] = value[0];
  HEAPF64[out / 8 + 1] = value[1];
  HEAPF64[out / 8 + 2] = value[2];
});
EM_JS(void, SketchfieldBatch, (int field, const double* points, int count,
                              double* distances, double* gradients), {
  Module.sketchfieldBatch(field, HEAPF64, points / 8, count,
                         distances / 8, gradients ? gradients / 8 : 0);
});
namespace {
// Two generations of seeds permit repeated forward calls at one simulation
// time without feeding their own results back into the search. At most eight
// geom pairs per instance. Additional pairs always use fresh discovery.
constexpr int kCacheValues = 2 * (16 + 4 * mjMAXFIELDSUPPORT);
struct Field {
  int id, resolution;
  mjtNum box[6];
  std::shared_ptr<const mujoco::plugin::sdf::FieldSurface> surface;
};
Field& Get(const mjData* d, int i) {
  return *reinterpret_cast<Field*>(d->plugin_data[i]);
}
int CacheSlots(const mjModel* m) { return m->ngeom < 8 ? m->ngeom : 8; }
const char* attributes[] = {"field", "cx", "cy", "cz", "hx", "hy", "hz", "resolution"};
void ParseAttributes(mjtNum* out, const char** names, const char** values) {
  for (int i = 0; i < 8; ++i) {
    out[i] = NAN;
    for (int j = 0; j < 8; ++j) {
      if (!std::strcmp(names[j], attributes[i])) {
        char* end;
        double value = std::strtod(values[j], &end);
        if (end != values[j] && !*end && std::isfinite(value)) out[i] = value;
      }
    }
  }
}
void Register() {
  mjpPlugin p;
  mjp_defaultPlugin(&p);
  p.name = "sketchfield.sdf";
  p.capabilityflags = mjPLUGIN_SDF;
  p.nattribute = 8;
  p.attributes = attributes;
  p.nstate = +[](const mjModel* m, int) {
    return CacheSlots(m) * (2 + kCacheValues);
  };
  p.init = +[](const mjModel* m, mjData* d, int i) {
    const char* value = mj_getPluginConfig(m, i, "field");
    char* end;
    double field = std::strtod(value, &end);
    if (end == value || *end || !std::isfinite(field) || field < 0 || field > 2147483646 || field != std::floor(field)) return -1;
    long resolution = std::strtol(mj_getPluginConfig(m, i, "resolution"), &end, 10);
    if (*end || resolution < 4 || resolution > 64) return -1;
    d->plugin_data[i] = reinterpret_cast<uintptr_t>(
        new Field{static_cast<int>(field), static_cast<int>(resolution), {}, nullptr});
    for (int k=0; k<6; ++k) {
      Get(d, i).box[k] = std::strtod(mj_getPluginConfig(m, i, attributes[k+1]), nullptr);
    }
    return 0;
  };
  p.destroy = +[](mjData* d, int i) {
    delete reinterpret_cast<Field*>(d->plugin_data[i]);
    d->plugin_data[i] = 0;
  };
  p.copy = +[](mjData* d, const mjModel*, const mjData* source, int i) {
    Get(d, i) = Get(source, i);
  };
  p.reset = +[](const mjModel* m, mjtNum* state, void*, int i) {
    if (state) mju_zero(state, m->plugin_statenum[i]);
  };
  p.compute = +[](const mjModel*, mjData*, int, int) {};
  p.sdf_distance = +[](const mjtNum* x, const mjData* d, int i) {
    return SketchfieldDistance(Get(d, i).id, x[0], x[1], x[2]);
  };
  p.sdf_gradient = +[](mjtNum* g, const mjtNum* x, const mjData* d, int i) {
    SketchfieldGradient(Get(d, i).id, x[0], x[1], x[2], g);
  };
  p.sdf_staticdistance = +[](const mjtNum* x, const mjtNum* a) { return SketchfieldDistance(static_cast<int>(a[0]), x[0], x[1], x[2]); };
  p.sdf_attribute = ParseAttributes;
  p.sdf_aabb = +[](mjtNum* out, const mjtNum* a) { for (int i = 0; i < 6; ++i) out[i] = a[i + 1]; };
  p.sdf_batch = +[](mjtNum* distances, mjtNum* gradients, const mjtNum* points,
                    int count, const mjData* d, int i) {
    SketchfieldBatch(Get(d, i).id, points, count, distances, gradients);
  };
  p.sdf_surface = +[](const mjData* d, int i, int* count) {
    Field& f = Get(d, i);
    if (!f.surface) {
      auto surface = std::make_shared<mujoco::plugin::sdf::FieldSurface>();
      surface->Build(f.box, f.resolution, [&](mjtNum* distances, mjtNum* gradients,
                                             const mjtNum* points, int n) {
        SketchfieldBatch(f.id, points, n, distances, gradients);
      });
      f.surface = std::move(surface);
    }
    return f.surface->Cells(count);
  };
  p.sdf_cache = +[](const mjModel* m, mjData* d, int i, int g1, int g2, int nvalue) -> mjtNum* {
    int slots = CacheSlots(m), stride = 2 + nvalue;
    if (!slots || nvalue != kCacheValues || m->plugin_statenum[i] != slots * stride) return nullptr;
    // Never evict a pair during a tick. A second forward() must see
    // exactly the same previous generation even with many colliders.
    mjtNum* state = d->plugin_state + m->plugin_stateadr[i];
    for (int slot = 0; slot < slots; ++slot, state += stride) {
      if (!state[0]) {
        state[0] = g1 + 1;
        state[1] = g2 + 1;
      }
      if (state[0] == g1 + 1 && state[1] == g2 + 1) return state + 2;
    }
    return nullptr;
  };
  mjp_registerPlugin(&p);
}
}
EMSCRIPTEN_BINDINGS(sketchfield_sdf) { Register(); }
