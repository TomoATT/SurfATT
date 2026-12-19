#pragma once

#include "config.h"
#include "parallel.h"
#include "input_params.h"
#include "model_grid.h"
#include "surf_grid.h"

#include <Eigen/Core>
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>
#include <stdexcept>
#include <string>
#include <vector>

namespace postproc {
    // Kernel density preconditioner for each active parameter, from its own
    // density: (|density|/max)^(-kdensity_coe), zero below the threshold.
    // Entries stay empty when kdensity is off or the density is too small.
    FieldVec kernel_density_precond(const FieldVec &kden);

    // grad[p] *= precond[p] for every non-empty preconditioner entry.
    void apply_precond(FieldVec &grad, const FieldVec &precond);

    // Smooth each active, non-empty component in place.
    void kernel_smooth(FieldVec &fields, const std::string &what = "kernels");
}

class PostProc {
public:
    // -----------------------------------------------------------------------
    // Singleton access — lazily constructed on first call to PP().
    //   Requires ModelGrid and InputParams to be ready beforehand.
    //   auto &pp = PostProc::PP();
    // -----------------------------------------------------------------------
    static PostProc &PP() {
        static PostProc inst;
        return inst;
    }

    PostProc();

    // -----------------------------------------------------------------------
    // InvGrid — inversion sub-grid (coarser than ModelGrid)
    // -----------------------------------------------------------------------
    struct InvGrid {
        int                       nset = 1;  // number of staggered sets
        // Each column is one staggered set: shape (nx, nset), (ny, nset), (nz, nset)
        Eigen::MatrixX<real_t>    xinv;
        Eigen::MatrixX<real_t>    yinv;
        Eigen::MatrixX<real_t>    zinv;

        int n_inv_I, n_inv_J, n_inv_K;

        // Match Fortran construct_inv_grids:
        //   n_inv : {ninvx, ninvy, ninvz}  (0 → use ModelGrid size)
        //   nset_ : number of staggered sets (n_inv_components)
        void init(const std::vector<int> &n_inv, int nset_);
        std::vector<real_t> fwd2inv(const Tensor3r &buf);
        Tensor3r inv2fwd(const real_t *buf);
        inline int I2V_INV_GRIDS(const int A, const int B, const int C, const int D) {
            // node arrays include 2 halo nodes per axis: (n_inv_*+2) nodes per set
            return (A*(n_inv_K+2)*(n_inv_J+2)*nset + B*(n_inv_K+2)*nset + C*nset + D);
        }
    };

    Tensor3r smooth(const Tensor3r &buf, bool is_ani = false);
    InvGrid inv_grid;      // isotropic inversion grid
    InvGrid inv_grid_ani;  // anisotropy inversion grid

private:
    PostProc(const PostProc &)            = delete;
    PostProc &operator=(const PostProc &) = delete;
    Tensor3r pde_smooth(const Tensor3r &buf, bool is_ani);
   

};