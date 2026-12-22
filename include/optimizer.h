#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <iostream>
#include <memory>
#include "mpi_funcs.h"
#include "config.h"
#include "input_params.h"
#include "grid.h"
#include "io.h"
#include "main_routines_inversion_mode.h"
#include "kernel_postprocessing.h"

class Optimizer {
public:
    Optimizer(InputParams& IP);
    virtual ~Optimizer();


    // model update function
    std::vector<CUSTOMREAL> model_update(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv, CUSTOMREAL& v_obj_inout, CUSTOMREAL& old_v_obj, bool is_line_search); // virtual function, can be override in derived classes.

protected:

    bool need_write_model     = false;
    bool need_write_original_kernel    = false;

    // true:  kernels are divided by pow(kernel density, Kdensity_coe) in process_kernels (gradient descent)
    // false: process_kernels returns the smoothed gradient only. Kernel density is used elsewhere (bfgs, in the initial inverse Hessian)
    bool density_normalization_in_processing = true;

    int n_total_loc_grid_points;    // number of local grid points
    CUSTOMREAL alpha;            // step length tried in line search
    CUSTOMREAL backup_alpha;     // backup of tried step length, used for reverse to original model in line search

    // line search bounds
    CUSTOMREAL alpha_R;                 // upper bound of step length
    CUSTOMREAL alpha_L;                 // lower bound of step length

    // for bfgs
    bool only_check_armijo_condition = false;   // if true, only check Armijo condition in line search, not check curvature condition

    // ---------------------------------------------------
    // ------------------ main function ------------------
    // ---------------------------------------------------

    // write out kernels 
    void write_original_kernels(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv);

    // smooth kernels (multigrid) + kernel normalization (kernel density normalization)
    virtual void processing_kernels(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv);

    // write out model_update (Ks_update_loc, Kxi_update_loc, Keta_update_loc)
    void write_model_update(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv);

    // determine step length (original method step-size controlled)
    void determine_step_length_controlled(InputParams& IP, Grid& grid, int i_inv, CUSTOMREAL& v_obj_inout, CUSTOMREAL& old_v_obj);

    // determine step length (line search method)
    std::vector<CUSTOMREAL> determine_step_length_line_search(InputParams& IP, Grid& grid, IO_utils& io, int i_inv, CUSTOMREAL& v_obj_inout);

    // set new model
    void set_new_model(InputParams& IP, Grid& grid, CUSTOMREAL step_length);

    // reverse new model to the original model (for line search)
    void reverse_to_original_model(InputParams& IP, Grid& grid, CUSTOMREAL step_length);

    // write new model
    void write_new_model(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv);

    // ---------------------------------------------------
    // ------------------ sub functions ------------------
    // ---------------------------------------------------

    // initialize and backup model update (perturbation)
    void initialize_and_backup_model_update(Grid& grid);

    // check kernel value range
    void check_kernel_value_range(Grid& grid);

    // check write model and kernel condition
    bool is_write_model(InputParams& IP, int& i_inv);
    bool is_write_kernel(InputParams& IP, int& i_inv);

    // dot product of two local arrays (size: loc_I*loc_J*loc_K) over the whole domain. Ghost points are excluded.
    CUSTOMREAL grid_value_dot_product(Grid& grid, const CUSTOMREAL* vec1, const CUSTOMREAL* vec2);

    // evaluate line search performance
    virtual bool check_conditions_for_line_search(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv, int sub_iter, int quit_sub_iter, CUSTOMREAL v_obj_inout, CUSTOMREAL v_obj_try){return false;};

  
};

#endif // OPTIMIZER_H