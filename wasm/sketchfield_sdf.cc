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
EM_JS(double, SketchfieldPair, (int field, double x, double y, double z,
                               double threshold, int projection, double* out), {
  return Module.sketchfieldPair(field, x, y, z, threshold, projection, out);
});
EM_JS(void, SketchfieldAudit, (int field, const char* event, int n), {
  Module.sketchfieldAudit(field, UTF8ToString(event), n);
});
namespace {
// Two generations of seeds permit repeated forward calls at one simulation
// time without feeding their own results back into the search. At most eight
// geom pairs per instance. Additional pairs always use fresh discovery.
constexpr int kCacheValues = 2 * (16 + 4 * mjMAXFIELDSUPPORT);
struct Field {
  int id, resolution, options;
  mjtNum box[6];
  std::shared_ptr<const mujoco::plugin::sdf::FieldSurface> surface;
};
Field& Get(const mjData* d, int i) {
  return *reinterpret_cast<Field*>(d->plugin_data[i]);
}
int CacheSlots(const mjModel* m) { return m->ngeom < 8 ? m->ngeom : 8; }
const char* attributes[] = {"field", "cx", "cy", "cz", "hx", "hy", "hz", "resolution", "options"};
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
// Cover a box by two balls after splitting its longest axis. This uses
// the same two-sided normalized field contract as center exclusion. Rotation
// preserves the radius, avoiding inflation to a target-aligned AABB.
bool Range(const Field& f, const mjtNum* center, const mjtNum* half,
           const mjtNum* rotation, mjtNum guard, mjtNum& lo, mjtNum& hi) {
  int axis = half[1] > half[0] ? 1 : 0;
  if (half[2] > half[axis]) axis = 2;
  mjtNum h[3], points[6], values[2];
  mju_copy3(h, half);
  h[axis] *= 0.5;
  for (int k=0; k<3; ++k) {
    mjtNum offset = h[axis] * (rotation ? rotation[3*k+axis] : (axis == k));
    points[k] = center[k] - offset;
    points[k+3] = center[k] + offset;
  }
  SketchfieldBatch(f.id, points, 2, values, nullptr);
  if (mju_isBad(values[0]) || mju_isBad(values[1])) return false;
  mjtNum radius = mju_norm3(h) + guard;
  lo = std::min(values[0], values[1]) - radius;
  hi = std::max(values[0], values[1]) + radius;
  return true;
}

void Register() {
  mjpPlugin p;
  mjp_defaultPlugin(&p);
  p.name = "sketchfield.sdf";
  p.capabilityflags = mjPLUGIN_SDF;
  p.nattribute = 9;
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
    const char* config = mj_getPluginConfig(m, i, "options");
    long options = config && *config ? std::strtol(config, &end, 10) : 0;
    if (*end || options < 0 || options > 63) return -1;
    d->plugin_data[i] = reinterpret_cast<uintptr_t>(
        new Field{static_cast<int>(field), static_cast<int>(resolution), static_cast<int>(options), {}, nullptr});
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
  p.sdf_options = +[](const mjData* d, int i) { return Get(d, i).options; };
  p.sdf_pair = +[](mjtNum* g, const mjtNum* x, mjtNum t, int projection, const mjData* d, int i) {
    return SketchfieldPair(Get(d, i).id, x[0], x[1], x[2], t, projection, g);
  };
  p.sdf_audit = +[](const mjData* d, int i, const char* name, int n) {
    SketchfieldAudit(Get(d, i).id, name, n);
  };
  p.sdf_lower = +[](mjtNum* lo, const mjtNum* center, const mjtNum* half,
                    const mjtNum* rotation, mjtNum guard, const mjData* d, int i) -> int {
    mjtNum hi;
    return Range(Get(d, i), center, half, rotation, guard, *lo, hi);
  };
  p.sdf_surface = +[](const mjData* d, int i, int* count) {
    Field& f = Get(d, i);
    if (!f.surface) {
      auto surface = std::make_shared<mujoco::plugin::sdf::FieldSurface>();
      surface->Build(f.box, f.resolution, [&](mjtNum* distances, mjtNum* gradients,
                                             const mjtNum* points, int n) {
        SketchfieldBatch(f.id, points, n, distances, gradients);
        if (f.options & mjSDF_AUDIT) {
          SketchfieldAudit(f.id, gradients ? "preparePair" : "prepareDistance", n);
        }
      }, [&](const mjtNum* box, mjtNum guard) {
        if (!(f.options & mjSDF_PREPARE)) return false;
        mjtNum lo, hi;
        bool known = Range(f, box, box+3, nullptr, guard, lo, hi);
        bool discard = known && (lo > 0 || hi < 0);
        if (f.options & mjSDF_AUDIT) {
          SketchfieldAudit(f.id, !known ? "prepareUnknown" : discard ? "empty" : "possible", 1);
        }
        return discard;
      }, f.options & mjSDF_REFINE);
      if (f.options & mjSDF_AUDIT) {
        int n, unresolved = 0;
        const auto* cells = surface->Cells(&n);
        for (int j = 0; j < n; ++j) unresolved += cells[j].skip == j+1 && !cells[j].sampled;
        SketchfieldAudit(f.id, "unresolved", unresolved);
        SketchfieldAudit(f.id, "surfaceBytes", n*sizeof(mjpSurfaceCell));
      }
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
