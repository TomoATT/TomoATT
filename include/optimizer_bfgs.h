#ifndef OPTIMIZER_BFGS_H
#define OPTIMIZER_BFGS_H

#include "optimizer.h"  

class Optimizer_bfgs : public Optimizer {
public:
    Optimizer_bfgs(InputParams& IP);
    ~Optimizer_bfgs();

private:

    const int Mbfgs = 5; // number of previous steps to store

    // kernel density lower than density_water_level * max(kernel density) is lifted to this level in the preconditioner,
    // to avoid extremely large update in the region (almost) without data
    const CUSTOMREAL density_water_level = 1e-3;

    // historical model and gradient
    // std::vector<CUSTOMREAL> array_3d_forward;
    // std::vector<CUSTOMREAL> array_3d_backward;

    // vectors in bfgs
    // 20260608:  move into loop to release memory immediately after use
    // std::vector<CUSTOMREAL> sk_s;       // s_k = m_{k+1} - m_k, model difference
    // std::vector<CUSTOMREAL> sk_xi;
    // std::vector<CUSTOMREAL> sk_eta;
    // std::vector<CUSTOMREAL> yk_s;       // y_k = g_{k+1} - g_k, gradient difference
    // std::vector<CUSTOMREAL> yk_xi;
    // std::vector<CUSTOMREAL> yk_eta;

    // std::vector<CUSTOMREAL> Ks_bfgs_loc;      // backup of bfgs gradient
    // std::vector<CUSTOMREAL> Kxi_bfgs_loc;
    // std::vector<CUSTOMREAL> Keta_bfgs_loc;

    // scalars in bfgs
    std::vector<CUSTOMREAL> alpha_bfgs;  // store alpha_i in two-loop recursion
    std::vector<CUSTOMREAL> rho;    // store rho_i in two-loop recursion



    // for line search
    std::vector<CUSTOMREAL> alpha_sub_iter;     // store tried step lengths
    std::vector<CUSTOMREAL> v_obj_sub_iter;     // store objective function values at tried step lengths
    std::vector<CUSTOMREAL> proj_sub_iter;      // store projection values at tried step lengths  
    std::vector<bool> armijo_sub_iter;                  // store Armijo condition results
    std::vector<bool> curvature_sub_iter;              // store curvature condition results


    // ---------------------------------------------------------
    // ------------------ specified functions ------------------
    // ---------------------------------------------------------

    // smooth kernels (multigrid) + bfgs descent direction (kernel density is applied to the initial inverse Hessian)
    void processing_kernels(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv) override;


    // ---------------------------------------------------
    // ------------------ sub functions ------------------
    // ---------------------------------------------------

    // write bfgs gradient ()
    void write_bfgs_gradient(Grid& grid, IO_utils& io, int& i_inv);

    // read bfgs gradient ()
    void read_bfgs_gradient_slowness(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& Ks_loc);
    void read_bfgs_gradient_xi(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& Kxi_loc);
    void read_bfgs_gradient_eta(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& Keta_loc);



    // calculate bfgs descent direction
    void calculate_bfgs_descent_direction(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv);

    // calculate diagonal preconditioner D = 1 / pow(kernel density, Kdensity_coe) at current model
    void calculate_density_preconditioner(InputParams& IP, Grid& grid, std::vector<CUSTOMREAL>& D_s, std::vector<CUSTOMREAL>& D_xi, std::vector<CUSTOMREAL>& D_eta);

    // backup bfgs gradient
    // void backup_bfgs_gradient(Grid& grid);

    // read and write histrorical model and gradient
    void get_model_dif_slowness(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& sk_s);
    void get_model_dif_xi(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& sk_xi);
    void get_model_dif_eta(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& sk_eta);
    
    void get_gradient_dif_slowness(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& yk_s);
    void get_gradient_dif_xi(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& yk_xi);
    void get_gradient_dif_eta(Grid& grid, IO_utils& io, int& i_inv, std::vector<CUSTOMREAL>& yk_eta);


    // evaluate line search performance
    bool check_conditions_for_line_search(InputParams& IP, Grid& grid, IO_utils& io, int& i_inv, int sub_iter, int quit_sub_iter, CUSTOMREAL v_obj_inout, CUSTOMREAL v_obj_try) override;


};


#endif // OPTIMIZER_BFGS_H