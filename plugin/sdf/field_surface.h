// Copyright 2026 Sketchfield contributors. Licensed under Apache-2.0.
#ifndef MUJOCO_PLUGIN_SDF_FIELD_SURFACE_H_
#define MUJOCO_PLUGIN_SDF_FIELD_SURFACE_H_

#include <algorithm>
#include <cmath>
#include <vector>

#include <mujoco/mujoco.h>

namespace mujoco::plugin::sdf {

// Immutable once built. The caller guarantees a normalized distance bound,
// including inside the solid. No triangle connectivity or interpolated field.
class FieldSurface {
 public:
  template<class Query, class Excludes>
  void Build(const mjtNum bounds[6], int resolution, Query query, Excludes excludes,
             bool refine) {
    cells_.clear();
    // Each node covers a box of grid cells. Split on integer boundaries so
    // resolution changes are gradual and thin axes do not inflate the work.
    struct Region { int lo[3], hi[3]; };
    Region root = {};
    mjtNum origin[3], pitch[3];
    mjtNum extent = 2 * std::max({bounds[3], bounds[4], bounds[5]});
    mjtNum guard = 2e-6 * (extent + mju_norm3(bounds));
    for (int i=0; i<3; i++) {
      origin[i] = bounds[i] - bounds[3+i];
      root.hi[i] = std::max(2, int(std::ceil(2*bounds[3+i]*resolution/extent)));
      pitch[i] = 2*bounds[3+i] / root.hi[i];
    }

    // Keep uncertain leaves even without a sign change. A finer pass below can
    // find a witness even when all corners have the same sign. Bracket-only sampling loses enclosed walls.
    std::vector<int> leaves;
    auto visit = [&](auto&& self, Region region) -> void {
      mjpSurfaceCell cell = {};
      int axis = -1;
      for (int i=0; i<3; i++) {
        cell.box[i] = origin[i] + (region.lo[i] + region.hi[i])*pitch[i]/2;
        cell.box[i+3] = (region.hi[i] - region.lo[i])*pitch[i]/2;
        if (region.hi[i] - region.lo[i] > 1 &&
            (axis < 0 || cell.box[i+3] > cell.box[axis+3])) axis = i;
      }
      mjtNum phi;
      query(&phi, nullptr, cell.box, 1);
      if (std::abs(phi) > mju_norm3(cell.box+3) + guard) return;
      if (excludes(cell.box, guard)) return;
      int idx = cells_.size();
      cells_.push_back(cell);
      if (axis < 0) {
        leaves.push_back(idx);
      } else {
        Region left = region;
        region.lo[axis] = left.hi[axis] = (region.lo[axis]+region.hi[axis])/2;
        self(self, left);
        self(self, region);
        if (int(cells_.size()) == idx+1) {
          cells_.pop_back();
          return;
        }
      }
      cells_[idx].skip = cells_.size();
    };
    visit(visit, root);

    Project(cells_, leaves, guard, query);

    // Refinement depends only on the local field. Compute it once, even if
    // many bodies later overlap this surface. A failed projection leaves
    // an unresolved region, never a synthetic contact or a separation proof.
    // One additional pass on unresolved cells. Also check for a second
    // wall behind a sample: an exterior point along the inward normal
    // suggests the local surface has folded back within this cell.
    for (int pass = 0; pass <= int(refine); ++pass) {
      std::vector<mjpSurfaceCell> tree;
      tree.reserve(cells_.size());
      std::vector<int> remap(cells_.size()+1);
      leaves.clear();
      for (int i=0; i<int(cells_.size()); ++i) {
        const auto& cell = cells_[i];
        remap[i] = tree.size();
        tree.push_back(cell);
        if (cell.skip != i+1) continue;
        if (cell.sampled) {
          if (!refine || pass) continue;
          mjtNum probe[3], phi;
          for (int k=0; k<3; ++k) {
            probe[k] = std::clamp(cell.point[k] - cell.normal[k]*mju_norm3(cell.box+3),
                                  cell.box[k]-cell.box[k+3], cell.box[k]+cell.box[k+3]);
          }
          query(&phi, nullptr, probe, 1);
          if (phi <= guard) continue;
          // Preserve the original witness in its own leaf.
          tree.push_back(cell);
          tree.back().skip = tree.size();
        }
        for (int child=0; child<8; ++child) {
          mjpSurfaceCell sub = {};
          for (int k=0; k<3; ++k) {
            sub.box[k+3] = cell.box[k+3]/2;
            sub.box[k] = cell.box[k] + ((child>>k)&1 ? 1 : -1)*sub.box[k+3];
          }
          mjtNum phi;
          query(&phi, nullptr, sub.box, 1);
          if (std::abs(phi) > mju_norm3(sub.box+3) + guard) continue;
          if (excludes(sub.box, guard)) continue;
          leaves.push_back(tree.size());
          sub.skip = tree.size()+1;
          tree.push_back(sub);
        }
      }
      remap.back() = tree.size();
      for (int i=0; i<int(cells_.size()); ++i) {
        tree[remap[i]].skip = remap[cells_[i].skip];
      }
      cells_.swap(tree);
      Project(cells_, leaves, guard, query);
    }
  }

  const mjpSurfaceCell* Cells(int* n) const {
    *n = cells_.size();
    return cells_.data();
  }

 private:
  template<class Query>
  static void Project(std::vector<mjpSurfaceCell>& cells,
                      const std::vector<int>& leaves, mjtNum guard, Query& query) {
    // Bounded Newton projection with raw derivatives. Limit each sample to
    // its cell. Neither a near miss nor a zero derivative invents a normal.
    constexpr int kBatch = 32;
    for (int first=0; first<int(leaves.size()); first+=kBatch) {
      int count = std::min(kBatch, int(leaves.size())-first);
      mjtNum x[3*kBatch], g[3*kBatch], d[kBatch];
      int indices[kBatch];
      for (int j=0; j<count; ++j) {
        indices[j] = leaves[first+j];
        mju_copy3(x+3*j, cells[indices[j]].box);
      }
      for (int it=0; count && it<5; ++it) {
        query(d, g, x, count);
        int next = 0;
        for (int j=0; j<count; ++j) {
          auto& cell = cells[indices[j]];
          mjtNum* p = x+3*j;
          mjtNum* grad = g+3*j;
          mjtNum length = mju_normalize3(grad);
          if (length < 1e-8) continue;
          if (std::abs(d[j]) <= guard * std::min(mjtNum(1), length)) {
            cell.sampled = 1;
            mju_copy3(cell.point, p);
            mju_copy3(cell.normal, grad);
            continue;
          }
          // The crossing of a curved patch can lie away from its center.
          // Clamp the proposal, then require a real field residual above.
          for (int i=0; i<3; ++i) {
            x[3*next+i] = std::clamp(p[i] - d[j]*grad[i]/length,
                                    cell.box[i]-cell.box[i+3], cell.box[i]+cell.box[i+3]);
          }
          indices[next++] = indices[j];
        }
        count = next;
      }
    }
  }

  std::vector<mjpSurfaceCell> cells_;
};

}  // namespace mujoco::plugin::sdf
#endif

