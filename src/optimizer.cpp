#include "optimizer.h"

Optimizer::Optimizer(InputParams& IP){

    n_total_loc_grid_points = loc_I * loc_J * loc_K;

}

Optimizer::~Optimizer(){}


std::vector<CUSTOMREAL> Optimizer::model_update(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv, CUSTOMREAL& v_obj_inout, CUSTOMREAL& old_v_obj, bool is_line_search) {

    std::vector<CUSTOMREAL> v_obj_misfit_line_search;

    // write out original kernels
    // Ks, Kxi, Keta, Ks_den, Kxi_den, Keta_den
    write_original_kernels(IP, grid, io, i_inv);

    // process kernels (specialized in derived classes)
    // Ks_loc, Keta_loc, Kxi_loc
    // --> 
    // Ks_update_loc, Keta_update_loc, Kxi_update_loc
    processing_kernels(IP, grid, io, i_inv);    // kernels have been broadcasted to all simultaneous groups 

    // write out model_update (perturbation)
    // Ks_update, Kxi_update, Keta_update, Ks_density_update, Kxi_density_update, Keta_density_update
    write_model_update(IP, grid, io, i_inv);


    // determine step length, and set new model
    if (!is_line_search){
        // step-size controlled implementation
        determine_step_length_controlled(IP, grid, i_inv, v_obj_inout, old_v_obj);
    } else {
        // line search implementation
        v_obj_misfit_line_search = determine_step_length_line_search(IP, grid, io, i_inv, v_obj_inout);
    }

    // write new model
    write_new_model(IP, grid, io, i_inv);

    // make station correction
    IP.station_correction_update(step_length_init_sc);

    // writeout temporary xdmf file
    if (IP.get_verbose_output_level())
        io.update_xdmf_file();

    synchronize_all_world();

    return v_obj_misfit_line_search;
}

// ---------------------------------------------------
// ------------------ main functions ------------------
// ---------------------------------------------------


// write out original kernels
void Optimizer::write_original_kernels(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv){
    if (is_write_kernel(IP, i_inv)) {
        // store kernel only in the first src datafile
        io.change_group_name_for_model();

        // write original kernel
        io.write_Ks(grid, i_inv);
        io.write_Keta(grid, i_inv);
        io.write_Kxi(grid, i_inv);

        // write original kernel density
        io.write_Ks_density(grid, i_inv);
        io.write_Kxi_density(grid, i_inv);
        io.write_Keta_density(grid, i_inv);
    }
    synchronize_all_world();
}


// VIRTUAL function, to be specialized in derived classes
// Ks_loc, Keta_loc, Kxi_loc
// --> 
// Ks_update_loc, Keta_update_loc, Kxi_update_loc
void Optimizer::processing_kernels(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv){}


// write out model_update (perturbation)
void Optimizer::write_model_update(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv){
    if (is_write_kernel(IP, i_inv)) {
        // store kernel only in the first src datafile
        io.change_group_name_for_model();

        // write model_update (perturbation)
        io.write_Ks_update(grid, i_inv);
        io.write_Keta_update(grid, i_inv);
        io.write_Kxi_update(grid, i_inv);

        // write kernel density with smoothing
        io.write_Ks_density_update(grid, i_inv);
        io.write_Kxi_density_update(grid, i_inv);
        io.write_Keta_density_update(grid, i_inv);
    }
}


// determine step length
void Optimizer::determine_step_length_controlled(InputParams& IP, Grid& grid, int i_inv, CUSTOMREAL& v_obj_inout, CUSTOMREAL& old_v_obj) {

    if(subdom_main && id_sim == 0){     // main of level 1 and level 3 determine step length
        // change stepsize
        // Option 1: the step length is modulated when obj changes.
        if (step_method == OBJ_DEFINED){
            if(i_inv != 0){
                if (v_obj_inout < old_v_obj) {
                    step_length_init    = std::min(step_length_max, step_length_init);
                    if(myrank == 0 && id_sim == 0){
                        std::cout << std::endl;
                        std::cout << "The obj keeps decreasing, from " << old_v_obj << " to " << v_obj_inout
                                << ", the step length is " << step_length_init << std::endl;
                        std::cout << std::endl;
                    }
                } else if (v_obj_inout >= old_v_obj) {
                    step_length_init    = std::max(step_length_min, step_length_init*step_length_decay);
                    if(myrank == 0 && id_sim == 0){
                        std::cout << std::endl;
                        std::cout << "The obj keep increases, from " << old_v_obj << " to " << v_obj_inout
                                << ", the step length decreases from " << step_length_init/step_length_decay
                                << " to " << step_length_init << std::endl;
                        std::cout << std::endl;
                    }
                }
            } else {
                if(myrank == 0 && id_sim == 0){
                    std::cout << std::endl;
                    std::cout << "At the first iteration, the step length is " << step_length_init << std::endl;
                    std::cout << std::endl;
                }
            }
        } else if (step_method == GRADIENT_DEFINED){
            // Option 2: we modulate the step length according to the angle between the previous and current gradient directions.
            // If the angle is less than XX degree, which means the model update direction is successive, we should enlarge the step size
            // Otherwise, the step length should decrease

            // Here, we consider not only slowness but also anisotropy. (In old version, only slowness was considered) 
            // So, the step length may be a little different from old codes methods.
            // For eg 1, the step length trajectory changes at the 26-th iteration for noise-free case. 

            CUSTOMREAL norm_grad = _0_CR;
            norm_grad  = grid_value_dot_product(grid, grid.Ks_update_loc, grid.Ks_update_loc);
            norm_grad += grid_value_dot_product(grid, grid.Kxi_update_loc, grid.Kxi_update_loc);
            norm_grad += grid_value_dot_product(grid, grid.Keta_update_loc, grid.Keta_update_loc);

            CUSTOMREAL norm_grad_previous = _0_CR;
            norm_grad_previous  = grid_value_dot_product(grid, grid.Ks_update_loc_previous, grid.Ks_update_loc_previous);
            norm_grad_previous += grid_value_dot_product(grid, grid.Kxi_update_loc_previous, grid.Kxi_update_loc_previous);
            norm_grad_previous += grid_value_dot_product(grid, grid.Keta_update_loc_previous, grid.Keta_update_loc_previous);

            CUSTOMREAL inner_product = _0_CR;
            inner_product  = grid_value_dot_product(grid, grid.Ks_update_loc_previous, grid.Ks_update_loc);
            inner_product += grid_value_dot_product(grid, grid.Kxi_update_loc_previous, grid.Kxi_update_loc);
            inner_product += grid_value_dot_product(grid, grid.Keta_update_loc_previous, grid.Keta_update_loc);

            CUSTOMREAL cos_angle = inner_product / (std::sqrt(norm_grad) * std::sqrt(norm_grad_previous));
            CUSTOMREAL angle = acos(cos_angle) * RAD2DEG;

            if(i_inv != 0){
                if (angle > step_length_gradient_angle){
                    CUSTOMREAL old_step_length = step_length_init;
                    step_length_init    = std::max(step_length_min, step_length_init * step_length_down);
                    if(myrank == 0 && id_sim == 0){
                        std::cout << std::endl;
                        std::cout << "The angle between two update directions is " << angle
                                << ". Because the angle is greater than " << step_length_gradient_angle << " degree, the step length decreases from "
                                << old_step_length << " to " << step_length_init << std::endl;
                        std::cout << std::endl;
                    }
                } else if (angle <= step_length_gradient_angle) {
                    CUSTOMREAL old_step_length = step_length_init;
                    step_length_init    = std::min(step_length_max, step_length_init * step_length_up);
                    if(myrank == 0 && id_sim == 0){
                        std::cout << std::endl;
                        std::cout << "The angle between two update directions is " << angle
                                << ". Because the angle is less than " << step_length_gradient_angle << " degree, the step length increases from "
                                << old_step_length << " to " << step_length_init << std::endl;
                        std::cout << std::endl;
                    }
                }
            } else {
                if(myrank == 0 && id_sim == 0){
                    std::cout << std::endl;
                    std::cout << "At the first iteration, the step length is " << step_length_init << std::endl;
                    std::cout << std::endl;
                }
            }
        } else {
            std::cout << std::endl;
            std::cout << "No supported method for step size change, step keep the same: " << step_length_init << std::endl;
            std::cout << std::endl;
        }
    }

    // broadcast the step_length (level 1， level 2, level 3)
    // no need to broadcast, because step_length is only used for model update by subdom_main and id_sim == 0,
    // broadcast_cr_single_inter_and_intra_sim(step_length_init,0);


    // std::cout << "id_sim " << id_sim << " process " << myrank << " set step length to " << step_length_init << std::endl;

    // set new model
    set_new_model(IP, grid, step_length_init);
}


// determine step length (line search method)
// (to do) output obj info of sub iters
std::vector<CUSTOMREAL> Optimizer::determine_step_length_line_search(InputParams& IP, Grid& grid, IO_utils& io, int i_inv, CUSTOMREAL& v_obj_inout) {
    
    std::vector<CUSTOMREAL> v_obj_misfit_line_search;

    if (myrank == 0 && id_sim == 0){
        std::cout << "Line search to determine step length starting ... " << std::endl;
    }


    // ----------------------- step 2, do line search -----------------------
    bool exit_flag = false;
    alpha = step_length_init;   // tried step length
    backup_alpha = alpha;       // backup of tried step length, used for reverse to original model
    int quit_sub_iter = 2;  // 2 mean maximum 3 sub-iterations; maximum sub-iteration number to quit (avoid too many sub-iterations) 

    alpha_L = _0_CR;    // lower bound of step length
    alpha_R = _0_CR;    // upper bound of step length

    only_check_armijo_condition = false;    // if true, only check Armijo condition in line search, not check curvature condition
                                            // it will be set true when both Armijo and curvature conditions are not satisfied in BFGS mode (check_conditions_for_line_search).
    // main line search iteration
    for(int sub_iter = 0; sub_iter <= 1000; sub_iter++){

        if (myrank == 0 && id_sim == 0){
            std::cout << "Line search sub-iteration " << sub_iter << ", try step length alpha = " << alpha << std::endl << std::endl;
        }

        // substep 1, --------- back to the original model ---------
        if (subdom_main && sub_iter != 0){   // for the first sub-iteration, we do not need to reverse to original model since the model has not been updated yet. For other sub-iterations, we need to reverse to original model before setting new model with new alpha.
            reverse_to_original_model(IP, grid, backup_alpha);
        }
        synchronize_all_world();
        
        // substep 2, --------- set new model with current alpha ---------
        if (subdom_main){
            set_new_model(IP, grid, alpha);
            backup_alpha = alpha;   // backup of tried step length, used for reverse to original model
        }
        synchronize_all_world();

        // substep 3, --------- forward modeling + adjoint field + kernel  ---------
        // -> Ks_loc; Ks_density_loc;
        v_obj_misfit_line_search = run_simulation_one_step(IP, grid, io, i_inv, true, false);
        CUSTOMREAL v_obj_try = v_obj_misfit_line_search[0];

        // substep 4, --------- process kernels ---------
        // Ks_loc, Keta_loc, Kxi_loc
        // --> 
        // Ks_processing_loc, Keta_processing_loc, Kxi_processing_loc
        Kernel_postprocessing::process_kernels(IP, grid, density_normalization_in_processing);

        // substep 5, --------- evaluate the update performance ---------     
        exit_flag = check_conditions_for_line_search(IP, grid, io, i_inv, sub_iter, quit_sub_iter, v_obj_inout, v_obj_try);
        if(exit_flag){
            break;
        }
        
    } // end for sub_iter

    // broadcast the step_length
    step_length_init = alpha;
    broadcast_cr_single(step_length_init,0);

    return v_obj_misfit_line_search;
}


// set new model
void Optimizer::set_new_model(InputParams& IP, Grid& grid, CUSTOMREAL step_length){

    if (subdom_main) {  // done by main of level 3
        if (id_sim == 0){   // update model by main of level 1, and then broadcast to other sim groups
            for (int k = 0; k < loc_K; k++) {
                for (int j = 0; j < loc_J; j++) {
                    for (int i = 0; i < loc_I; i++) {
                        // update
                        grid.fun_loc[I2V(i,j,k)] *= (_1_CR - grid.Ks_update_loc[I2V(i,j,k)  ] * step_length);
                        grid.xi_loc[I2V(i,j,k)]  -=          grid.Kxi_update_loc[I2V(i,j,k) ] * step_length;
                        grid.eta_loc[I2V(i,j,k)] -=          grid.Keta_update_loc[I2V(i,j,k)] * step_length;

                    }
                }
            }
            // shared values on the boundary
            grid.send_recev_boundary_data(grid.fun_loc);
            grid.send_recev_boundary_data(grid.xi_loc);
            grid.send_recev_boundary_data(grid.eta_loc);
        }
        
        // broadcast new model among all simultaneous groups (level 1)
        broadcast_cr_inter_sim(grid.fun_loc, loc_I*loc_J*loc_K, 0);
        broadcast_cr_inter_sim(grid.xi_loc,  loc_I*loc_J*loc_K, 0);
        broadcast_cr_inter_sim(grid.eta_loc, loc_I*loc_J*loc_K, 0);
    } // end if subdom_main

    // since model is update. The written traveltime field should be discraded
    // initialize is_T_written_into_file
    for (auto iter = IP.src_map.begin(); iter != IP.src_map.end(); iter++){
        if (proc_store_srcrec) // only proc_store_srcrec has the src_map object
            iter->second.is_T_written_into_file = false;
    }
}

// reverse new model to the original model (for line search)
void Optimizer::reverse_to_original_model(InputParams& IP, Grid& grid, CUSTOMREAL step_length){

    if (subdom_main) {  // done by main of level 3
        if (id_sim == 0){   // update model by main of level 1, and then broadcast to other sim groups
            for (int k = 0; k < loc_K; k++) {
                for (int j = 0; j < loc_J; j++) {
                    for (int i = 0; i < loc_I; i++) {
                        // update
                        grid.fun_loc[I2V(i,j,k)] /= (_1_CR - grid.Ks_update_loc[I2V(i,j,k)  ] * step_length);
                        grid.xi_loc[I2V(i,j,k)]  +=          grid.Kxi_update_loc[I2V(i,j,k) ] * step_length;
                        grid.eta_loc[I2V(i,j,k)] +=          grid.Keta_update_loc[I2V(i,j,k)] * step_length;

                    }
                }
            }

            // shared values on the boundary
            grid.send_recev_boundary_data(grid.fun_loc);
            grid.send_recev_boundary_data(grid.xi_loc);
            grid.send_recev_boundary_data(grid.eta_loc);
        }

        // broadcast new model among all simultaneous groups (level 1)
        broadcast_cr_inter_sim(grid.fun_loc, loc_I*loc_J*loc_K, 0);
        broadcast_cr_inter_sim(grid.xi_loc,  loc_I*loc_J*loc_K, 0);
        broadcast_cr_inter_sim(grid.eta_loc, loc_I*loc_J*loc_K, 0);

    } // end if subdom_main

    // since model is update. The written traveltime field should be discraded
    // initialize is_T_written_into_file
    for (auto iter = IP.src_map.begin(); iter != IP.src_map.end(); iter++){
        if (proc_store_srcrec) // only proc_store_srcrec has the src_map object
            iter->second.is_T_written_into_file = false;
    }
}


// write out new models
void Optimizer::write_new_model(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv){
    if (is_write_model(IP, i_inv)) {
        //io.change_xdmf_obj(0); // change xmf file for next src
        io.change_group_name_for_model();

        // write out model info
        io.write_vel(grid, i_inv+1);
        io.write_xi( grid, i_inv+1);
        io.write_eta(grid, i_inv+1);

        // if (IP.get_verbose_output_level()){
        //     io.write_a(grid,   i_inv+1);
        //     io.write_b(grid,   i_inv+1);
        //     io.write_c(grid,   i_inv+1);
        //     io.write_f(grid,   i_inv+1);
        //     io.write_fun(grid, i_inv+1);
        // }
    }
}


// ---------------------------------------------------
// ------------------ sub functions ------------------
// ---------------------------------------------------


// initialize and backup model_update (perturbation)
void Optimizer::initialize_and_backup_model_update(Grid& grid) {
    if (subdom_main && id_sim == 0){ // main of level 3 and main of level 1
        // initiaize and backup model_update (perturbation) params
        for (int k = 0; k < loc_K; k++) {
            for (int j = 0; j < loc_J; j++) {
                for (int i = 0; i < loc_I; i++) {

                    // backup previous model_update (perturbation)
                    grid.Ks_update_loc_previous[I2V(i,j,k)]   = grid.Ks_update_loc[I2V(i,j,k)];
                    grid.Keta_update_loc_previous[I2V(i,j,k)] = grid.Keta_update_loc[I2V(i,j,k)];
                    grid.Kxi_update_loc_previous[I2V(i,j,k)]  = grid.Kxi_update_loc[I2V(i,j,k)];

                    // initialize model_update (perturbation)
                    grid.Ks_update_loc[I2V(i,j,k)]   = _0_CR;
                    grid.Keta_update_loc[I2V(i,j,k)] = _0_CR;
                    grid.Kxi_update_loc[I2V(i,j,k)]  = _0_CR;

                }
            }
        }
    }

    // synchronize all processes
    synchronize_all_world();
}


// check kernel value range
void Optimizer::check_kernel_value_range(Grid& grid) {
    if (subdom_main && id_sim==0){ // main of level 3 and level 1
        // check kernel
        CUSTOMREAL max_kernel = _0_CR;
        for (int k = 0; k < loc_K; k++) {
            for (int j = 0; j < loc_J; j++) {
                for (int i = 0; i < loc_I; i++) {
                    max_kernel = std::max(max_kernel, std::abs(grid.Ks_loc[I2V(i,j,k)]));
                    max_kernel = std::max(max_kernel, std::abs(grid.Kxi_loc[I2V(i,j,k)]));
                    max_kernel = std::max(max_kernel, std::abs(grid.Keta_loc[I2V(i,j,k)]));
                }
            }
        }

        // gather max_kernel from all processes
        CUSTOMREAL tmp;
        allreduce_cr_single_max(max_kernel, tmp);
        max_kernel = tmp;

        if (max_kernel <= eps) {    
            std::cout << "Error: max_kernel is near zero (less than 10^-12), check data residual and whether no data is used" << std::endl;
            exit(1);
        }
    }
}


// check write model and kernel condition
bool Optimizer::is_write_model(InputParams& IP, int& i_inv){
    bool is_write = false;

    is_write =  (id_sim == 0 && subdom_main) &&         //  read and write can only be done by main process (level 3) in main simulateous group (level 1)
                (need_write_model ||                    // if this method needs to read and write model,
                IP.get_if_output_in_process() ||        // or users request to write the model at intermediate iterations
                (i_inv >= IP.get_max_iter_inv() - 2));  // or at the last two iterations
    return is_write;
}


bool Optimizer::is_write_kernel(InputParams& IP, int& i_inv){
    bool is_write = false;

    is_write =  (id_sim == 0 && subdom_main) &&             //  read and write can only be done by main process (level 3) in main simulateous group (level 1)
                IP.get_if_output_kernel() &&                // if users request to write the kernel
                (IP.get_if_output_in_process() ||           // if users request to writeat intermediate iterations
                (i_inv >= IP.get_max_iter_inv() - 2));      // or at the last two iterations

    return is_write;
}


// dot product of two local arrays over the whole domain
// Ghost points belong to the neighboring subdomains. They are excluded, so that each grid point is counted only once
// and the result does not depend on the domain decomposition.
CUSTOMREAL Optimizer::grid_value_dot_product(Grid& grid, const CUSTOMREAL* vec1, const CUSTOMREAL* vec2){
    const int i_start = grid.get_i_start_loc();
    const int n_i     = grid.get_i_end_loc() - i_start + 1;

    CUSTOMREAL local_sum = _0_CR;
    for (int k = grid.get_k_start_loc(); k <= grid.get_k_end_loc(); k++) {
        for (int j = grid.get_j_start_loc(); j <= grid.get_j_end_loc(); j++) {
            const int idx = I2V(i_start,j,k);
            local_sum += dot_product(vec1 + idx, vec2 + idx, n_i);
        }
    }

    CUSTOMREAL global_sum;
    allreduce_cr_single(local_sum, global_sum);  // reduce among level 2 (multiple subdomains)
    return global_sum;
}


