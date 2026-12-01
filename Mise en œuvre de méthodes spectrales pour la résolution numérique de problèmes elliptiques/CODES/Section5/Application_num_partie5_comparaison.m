% Comparaison 2D : Collocation Faible (Galerkin) vs Collocation Forte
% -------------------------------------------------------------------------
clear; clc; close all;

% Paramètres 
alpha = 1; 
omega_ssor = 1.5; 
tol_cg = 1e-12;   
maxit_cg = 2000;  

% -------------------------------------------------------------------------
% Définition des solutions exactes et seconds membres
% -------------------------------------------------------------------------
X_inf  = @(x) sin(3*pi*x) .* (x.^2 - 1);
Y_inf  = @(y) cos(2*pi*y) .* (y.^2 - 1);
dX_inf = @(x) 3*pi*cos(3*pi*x).*(x.^2 - 1) + 2*x.*sin(3*pi*x);
dY_inf = @(y) -2*pi*sin(2*pi*y).*(y.^2 - 1) + 2*y.*cos(2*pi*y);
d2X_inf = @(x) sin(3*pi*x).*(2 - 9*pi^2*(x.^2 - 1)) + 12*pi*x.*cos(3*pi*x);
d2Y_inf = @(y) cos(2*pi*y).*(2 - 4*pi^2*(y.^2 - 1)) - 8*pi*y.*sin(2*pi*y);

u_inf_exact = @(x, y) X_inf(x) .* Y_inf(y); 
f_inf_exact = @(x, y) -(d2X_inf(x).*Y_inf(y) + X_inf(x).*d2Y_inf(y)) + alpha * u_inf_exact(x, y);

X_c5  = @(x) (x.^2 - 1) .* x.^6 .* log(x.^2 + (x==0));
Y_c5  = @(y) (y.^2 - 1) .* y.^6 .* log(y.^2 + (y==0));
dX_c5 = @(x) (8*x.^7 - 6*x.^5) .* log(x.^2 + (x==0)) + 2*x.^7 - 2*x.^5;
dY_c5 = @(y) (8*y.^7 - 6*y.^5) .* log(y.^2 + (y==0)) + 2*y.^7 - 2*y.^5;
d2X_c5 = @(x) (56*x.^6 - 30*x.^4) .* log(x.^2 + (x==0)) + 30*x.^6 - 22*x.^4;
d2Y_c5 = @(y) (56*y.^6 - 30*y.^4) .* log(y.^2 + (y==0)) + 30*y.^6 - 22*y.^4;

u_c5_exact = @(x, y) X_c5(x) .* Y_c5(y); 
f_c5_exact = @(x, y) -(d2X_c5(x).*Y_c5(y) + X_c5(x).*d2Y_c5(y)) + alpha * u_c5_exact(x, y);

% Grille fine
x_fine = linspace(-1, 1, 100)'; 
[X_fine, Y_fine] = ndgrid(x_fine, x_fine);
u_inf_fine = u_inf_exact(X_fine, Y_fine);
dx_u_inf_fine = dX_inf(X_fine) .* Y_inf(Y_fine);
dy_u_inf_fine = X_inf(X_fine) .* dY_inf(Y_fine);

u_c5_fine = u_c5_exact(X_fine, Y_fine);
dx_u_c5_fine = dX_c5(X_fine) .* Y_c5(Y_fine);
dy_u_c5_fine = X_c5(X_fine) .* dY_c5(Y_fine);

% Initialisations
N_vals = 4:2:50; 
num_runs = 5; 

err_faible_Linf_inf = zeros(size(N_vals)); err_faible_H1_inf = zeros(size(N_vals));
err_faible_Linf_c5  = zeros(size(N_vals)); err_faible_H1_c5  = zeros(size(N_vals));
err_forte_Linf_inf  = zeros(size(N_vals)); err_forte_H1_inf  = zeros(size(N_vals));
err_forte_Linf_c5   = zeros(size(N_vals)); err_forte_H1_c5   = zeros(size(N_vals));

time_faible_cg   = zeros(size(N_vals)); time_faible_jac  = zeros(size(N_vals));
time_faible_ssor = zeros(size(N_vals)); time_forte       = zeros(size(N_vals));
cond_faible = zeros(size(N_vals)); cond_forte = zeros(size(N_vals));

% -------------------------------------------------------------------------
% Boucle de résolution
% -------------------------------------------------------------------------
disp('Calculs en cours...');

for idx = 1:length(N_vals)
    N = N_vals(idx); size_1d = N - 1; size_2d = size_1d^2; 
    
    % -------------------------------------------------------------------------
    % COLLOCATION FAIBLE 
    S_1D = spalloc(size_1d, size_1d, 3*size_1d); M_1D = spalloc(size_1d, size_1d, 3*size_1d);
    for k = 0:N-2 
        S_1D(k+1, k+1) = 4*k + 6; 
        M_1D(k+1, k+1) = 2/(2*k+1) + 2/(2*k+5);
        if k+2 <= N-2 
            M_1D(k+1, k+3) = -2/(2*k+5); M_1D(k+3, k+1) = -2/(2*k+5);
        end
    end
    A_faible = kron(M_1D, S_1D) + kron(S_1D, M_1D) + alpha * kron(M_1D, M_1D);
    cond_faible(idx) = condest(A_faible);
    
    [xq, wq] = gauss_lobatto(N+2);
    F_inf = zeros(size_1d, size_1d); F_c5 = zeros(size_1d, size_1d);
    for k = 0:N-2
        phi_k = legendreP(k, xq) - legendreP(k+2, xq);
        for l = 0:N-2
            phi_l = legendreP(l, xq) - legendreP(l+2, xq);
            [Xq, Yq] = ndgrid(xq, xq); Phi_2D = phi_k * phi_l'; W_2D = wq * wq';
            F_inf(k+1, l+1) = sum(W_2D .* f_inf_exact(Xq, Yq) .* Phi_2D, 'all');
            F_c5(k+1, l+1)  = sum(W_2D .* f_c5_exact(Xq, Yq) .* Phi_2D, 'all');
        end
    end
    vec_F_inf = F_inf(:); vec_F_c5 = F_c5(:);
    

    
   % GC Standard (Sans préconditionneur)
    tic; 
    for r=1:num_runs
        [c_faible_inf, ~, ~] = resoudre_gcp(A_faible, vec_F_inf, tol_cg, maxit_cg, 'aucun'); 
        [c_faible_c5, ~, ~]  = resoudre_gcp(A_faible, vec_F_c5, tol_cg, maxit_cg, 'aucun'); 
    end
    time_faible_cg(idx) = toc/num_runs;
    
    % GC + Jacobi
    tic; 
    for r=1:num_runs
        [~, ~, ~] = resoudre_gcp(A_faible, vec_F_inf, tol_cg, maxit_cg, 'jacobi'); 
        [~, ~, ~] = resoudre_gcp(A_faible, vec_F_c5, tol_cg, maxit_cg, 'jacobi'); 
    end
    time_faible_jac(idx) = toc/num_runs;
    
    % GC + SSOR
    tic; 
    for r=1:num_runs
        [~, ~, ~] = resoudre_gcp(A_faible, vec_F_inf, tol_cg, maxit_cg, 'ssor'); 
        [~, ~, ~] = resoudre_gcp(A_faible, vec_F_c5, tol_cg, maxit_cg, 'ssor'); 
    end
    time_faible_ssor(idx) = toc/num_runs;

    % -------------------------------------------------------------------------
    % COLLOCATION FORTE 
    [xq_col, ~] = gauss_lobatto(N+1); x_col = xq_col(2:end-1); [X_col, Y_col] = ndgrid(x_col, x_col);
    B_1D = zeros(size_1d, size_1d); D_1D = zeros(size_1d, size_1d);
    for k = 0:N-2 
        [Lk, ~, Lk_pp] = legendre_eval(k, x_col); [Lk2, ~, Lk2_pp] = legendre_eval(k+2, x_col);
        B_1D(:, k+1) = Lk - Lk2; D_1D(:, k+1) = Lk_pp - Lk2_pp;   
    end
    A_forte = -kron(B_1D, D_1D) - kron(D_1D, B_1D) + alpha * kron(B_1D, B_1D);
    cond_forte(idx) = cond(A_forte);
    
    F_col_inf = f_inf_exact(X_col, Y_col); F_col_c5  = f_c5_exact(X_col, Y_col);
    tic; for r=1:num_runs, c_forte_inf = A_forte \ F_col_inf(:); c_forte_c5 = A_forte \ F_col_c5(:); end
    time_forte(idx) = toc/num_runs;
    

    % -------------------------------------------------------------------------
    % RECONSTRUCTION ET ERREURS 
    [u_f_inf, dx_f_inf, dy_f_inf] = reconstruct_2D(reshape(c_faible_inf, [size_1d, size_1d]), N, x_fine);
    [u_f_c5,  dx_f_c5,  dy_f_c5]  = reconstruct_2D(reshape(c_faible_c5, [size_1d, size_1d]), N, x_fine);
    [u_ft_inf, dx_ft_inf, dy_ft_inf] = reconstruct_2D(reshape(c_forte_inf, [size_1d, size_1d]), N, x_fine);
    [u_ft_c5,  dx_ft_c5,  dy_ft_c5]  = reconstruct_2D(reshape(c_forte_c5, [size_1d, size_1d]), N, x_fine);
    
    err_faible_Linf_inf(idx) = max(abs(u_f_inf(:) - u_inf_fine(:)));
    err_faible_Linf_c5(idx)  = max(abs(u_f_c5(:)  - u_c5_fine(:)));
    err_forte_Linf_inf(idx)  = max(abs(u_ft_inf(:) - u_inf_fine(:)));
    err_forte_Linf_c5(idx)   = max(abs(u_ft_c5(:)  - u_c5_fine(:)));
    
    err_faible_H1_inf(idx) = calc_H1(u_f_inf, dx_f_inf, dy_f_inf, u_inf_fine, dx_u_inf_fine, dy_u_inf_fine, x_fine);
    err_faible_H1_c5(idx)  = calc_H1(u_f_c5,  dx_f_c5,  dy_f_c5,  u_c5_fine, dx_u_c5_fine, dy_u_c5_fine, x_fine);
    err_forte_H1_inf(idx)  = calc_H1(u_ft_inf, dx_ft_inf, dy_ft_inf, u_inf_fine, dx_u_inf_fine, dy_u_inf_fine, x_fine);
    err_forte_H1_c5(idx)   = calc_H1(u_ft_c5,  dx_ft_c5,  dy_ft_c5,  u_c5_fine, dx_u_c5_fine, dy_u_c5_fine, x_fine);
end

% -------------------------------------------------------------------------
% Affichage des résultats 
% -------------------------------------------------------------------------
DOF = (N_vals - 1).^2; 
disp('Affichage en cours...');




% -------------------------------------------------------------------------
% Figure 1: Erreur en fonction de la taille (Linf et H1)

figure('Name', 'Erreur vs Taille', 'Position', [50, 50, 1000, 500]); 

loglog(DOF, err_faible_Linf_inf, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
loglog(DOF, err_faible_Linf_c5, '-^c', 'LineWidth', 1.5, 'MarkerFaceColor', 'c');
loglog(DOF, err_forte_Linf_inf, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(DOF, err_forte_Linf_c5, '-dm', 'LineWidth', 1.5, 'MarkerFaceColor', 'm');
%---------------------------------------------------------------------------------
loglog(DOF, err_faible_H1_inf, '--ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
loglog(DOF, err_faible_H1_c5, '--^c', 'LineWidth', 1.5, 'MarkerFaceColor', 'c');
loglog(DOF, err_forte_H1_inf, '--sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(DOF, err_forte_H1_c5, '--dm', 'LineWidth', 1.5, 'MarkerFaceColor', 'm');
grid on; ax=gca; ax.FontSize=20; ax.GridLineStyle=':';
xlabel('Degrés de liberté'); ylabel('Erreur'); title('Evolution de l''erreur en fonction de la taille');
lgd=legend('Faible C^\infty (L^\infty)', 'Faible C^5 (L^\infty)', 'Forte C^\infty (L^\infty)', 'Forte C^5 (L^\infty)', ...
    'Faible C^\infty (H^1)', 'Faible C^5 (H^1)', 'Forte C^\infty (H^1)', 'Forte C^5 (H^1)', 'Location', 'southwest');

fontsize(lgd,15,'points');


% -------------------------------------------------------------------------
% Figure 2: Temps et Conditionnement en fonction de la taille

figure('Name', 'Performances Numériques', 'Position', [100, 100, 1000, 500]);
subplot(1, 2, 1);
loglog(DOF, time_forte, '-sk', 'LineWidth', 1.5, 'MarkerFaceColor', 'k'); hold on;
loglog(DOF, time_faible_cg, '-ob', 'LineWidth', 1.5);
loglog(DOF, time_faible_jac, '-^g', 'LineWidth', 1.5);
loglog(DOF, time_faible_ssor, '-dm', 'LineWidth', 1.5);
grid on; ax=gca; ax.FontSize=20; ax.GridLineStyle=':';
xlabel('Degrés de liberté'); ylabel('Temps (s)'); title('Temps CPU vs Taille');
lgd=legend('Forte (\)', 'Faible (CG)', 'Faible (CG+Jac)', 'Faible (CG+SSOR)', 'Location', 'northwest');
fontsize(lgd,15,'points');

subplot(1, 2, 2);
loglog(DOF, cond_faible, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
loglog(DOF, cond_forte, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
grid on; ax=gca; ax.FontSize=20; ax.GridLineStyle=':';
xlabel('Degrés de liberté'); ylabel('\kappa(A)'); title('Conditionnement vs Taille');
lgd=legend('Matrice Faible', 'Matrice Forte', 'Location', 'northwest');
fontsize(lgd,15,'points');







% -------------------------------------------------------------------------
% Figure 3: Taux de convergence vs Taille 
% Calculs des taux valides (> 1e-12 pour éviter le bruit de la précision machine)

% Variables pour C^5
valid_f = err_faible_Linf_c5 > 1e-12; N_v_f = N_vals(valid_f)-1; err_f = err_faible_Linf_c5(valid_f);
valid_t = err_forte_Linf_c5 > 1e-12;  N_v_t = N_vals(valid_t)-1; err_t = err_forte_Linf_c5(valid_t);
valid_f_h1 = err_faible_H1_c5 > 1e-12; N_v_f_h1 = N_vals(valid_f_h1)-1; err_f_h1 = err_faible_H1_c5(valid_f_h1);
valid_t_h1 = err_forte_H1_c5 > 1e-12;  N_v_t_h1 = N_vals(valid_t_h1)-1; err_t_h1 = err_forte_H1_c5(valid_t_h1);

% Variables pour C^infini
valid_f_inf = err_faible_Linf_inf > 1e-12; N_v_f_inf = N_vals(valid_f_inf)-1; err_f_inf = err_faible_Linf_inf(valid_f_inf);
valid_t_inf = err_forte_Linf_inf > 1e-12;  N_v_t_inf = N_vals(valid_t_inf)-1; err_t_inf = err_forte_Linf_inf(valid_t_inf);
valid_f_h1_inf = err_faible_H1_inf > 1e-12; N_v_f_h1_inf = N_vals(valid_f_h1_inf)-1; err_f_h1_inf = err_faible_H1_inf(valid_f_h1_inf);
valid_t_h1_inf = err_forte_H1_inf > 1e-12;  N_v_t_h1_inf = N_vals(valid_t_h1_inf)-1; err_t_h1_inf = err_forte_H1_inf(valid_t_h1_inf);


figure('Name', 'Taux de Convergence', 'Position', [150, 150, 1100, 600]);
% Paramètre de lissage par moyenne glissante
fenetre = 3; 


% Tracé des courbes C infini

if length(err_f_inf) >= 2
    taux_f_inf = -diff(log(err_f_inf)) ./ diff(log(N_v_f_inf));
    plot((N_v_f_inf(1:end-1)+N_v_f_inf(2:end))/2, taux_f_inf, '-*c', 'LineWidth', 1.5, 'MarkerFaceColor', 'c'); hold on;
end
if length(err_t_inf) >= 2
    taux_t_inf = -diff(log(err_t_inf)) ./ diff(log(N_v_t_inf));
    taux_t_inf_lisse = movmean(taux_t_inf, fenetre);
    plot((N_v_t_inf(1:end-1)+N_v_t_inf(2:end))/2, taux_t_inf_lisse, '-xm', 'LineWidth', 1.5);
end
if length(err_f_h1_inf) >= 2
    taux_f_h1_inf = -diff(log(err_f_h1_inf)) ./ diff(log(N_v_f_h1_inf));
    plot((N_v_f_h1_inf(1:end-1)+N_v_f_h1_inf(2:end))/2, taux_f_h1_inf, '--*c', 'LineWidth', 1.5, 'MarkerFaceColor', 'c');
end
if length(err_t_h1_inf) >= 2
    taux_t_h1_inf = -diff(log(err_t_h1_inf)) ./ diff(log(N_v_t_h1_inf));
    taux_t_h1_inf_lisse = movmean(taux_t_h1_inf, fenetre);
    plot((N_v_t_h1_inf(1:end-1)+N_v_t_h1_inf(2:end))/2, taux_t_h1_inf_lisse, '--xm', 'LineWidth', 1.5);
end


% Tracé des courbes C^5 

if length(err_f) >= 2
    taux_f = -diff(log(err_f)) ./ diff(log(N_v_f));
    plot((N_v_f(1:end-1)+N_v_f(2:end))/2, taux_f, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); 
end
if length(err_t) >= 2
    taux_t = -diff(log(err_t)) ./ diff(log(N_v_t));
    taux_t_lisse = movmean(taux_t, fenetre);
    plot((N_v_t(1:end-1)+N_v_t(2:end))/2, taux_t_lisse, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
end
if length(err_f_h1) >= 2
    taux_f_h1 = -diff(log(err_f_h1)) ./ diff(log(N_v_f_h1));
    plot((N_v_f_h1(1:end-1)+N_v_f_h1(2:end))/2, taux_f_h1, '--ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
end
if length(err_t_h1) >= 2
    taux_t_h1 = -diff(log(err_t_h1)) ./ diff(log(N_v_t_h1));
    taux_t_h1_lisse = movmean(taux_t_h1, fenetre);
    plot((N_v_t_h1(1:end-1)+N_v_t_h1(2:end))/2, taux_t_h1_lisse, '--sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
end

% Lignes de référence
yline(6, ':k', 'Ordre asympt. (C^5)', 'LineWidth', 1.5);
yline(5, ':k', 'Perte de 1 ordre (C^5 H1)', 'LineWidth', 1.5);

% Esthétique du graphique
grid on; ax=gca; ax.FontSize=20; ax.GridLineStyle=':';
xlabel('Points (N-1)'); ylabel('Taux p'); 
title('Taux de convergence local (Lissage appliqué sur méthode forte)');

% Limitation de l'axe Y pour voir la stagnation de C^5 malgré l'explosion de C^inf
ylim([0, 15]); 

% Légende sur 2 colonnes pour ne pas prendre trop de place
lgd=legend('Faible C^\infty (L^\infty)', 'Forte C^\infty (L^\infty)', ...
       'Faible C^\infty (H^1)', 'Forte C^\infty (H^1)', ...
       'Faible C^5 (L^\infty)', 'Forte C^5 (L^\infty) lissée', ...
       'Faible C^5 (H^1)', 'Forte C^5 (H^1) lissée', ...
       'NumColumns', 2, 'Location', 'northeast');


fontsize(lgd,15,'points');



% -------------------------------------------------------------------------
% Figure 4: Erreur en fonction du temps (Efficacité pour C^5)



figure('Name', 'Efficacite (Erreur vs Temps)', 'Position', [200, 200, 1000, 500]);

loglog(time_forte, err_forte_Linf_c5, '-sk', 'LineWidth', 1.5, 'MarkerFaceColor', 'k'); hold on;
loglog(time_faible_cg, err_faible_Linf_c5, '-ob', 'LineWidth', 1.5);
loglog(time_faible_jac, err_faible_Linf_c5, '-^g', 'LineWidth', 1.5);
loglog(time_faible_ssor, err_faible_Linf_c5, '-dm', 'LineWidth', 1.5);
loglog(time_forte, err_forte_H1_c5, '--sk', 'LineWidth', 1.5, 'MarkerFaceColor', 'k'); 
loglog(time_faible_cg, err_faible_H1_c5, '--ob', 'LineWidth', 1.5);
loglog(time_faible_jac, err_faible_H1_c5, '--^g', 'LineWidth', 1.5);
loglog(time_faible_ssor, err_faible_H1_c5, '--dm', 'LineWidth', 1.5);
grid on; ax=gca; ax.FontSize=20; ax.GridLineStyle=':';
xlabel('Temps de résolution CPU (s)'); ylabel('Erreur'); title('Profil d''éfficacité ');
lgd=legend('Forte (\) - L^\infty', 'Faible (CG) - L^\infty', 'Faible (CG+Jac) - L^\infty', 'Faible (CG+SSOR) - L^\infty',...
    'Forte (\) - H^1', 'Faible (CG) - H^1', 'Faible (CG+Jac) - H^1', 'Faible (CG+SSOR) - H^1', 'Location', 'southwest');
fontsize(lgd,15,'points');




% ------------------------------------------------------------------------
% Visualisation de la structure des matrices

N_visu = 8; % On prend un petit N pour bien voir la structure
size_1d = N_visu - 1;

% Reconstruction Matrice Faible (Galerkin) 
S_1D = spalloc(size_1d, size_1d, 3*size_1d); 
M_1D = spalloc(size_1d, size_1d, 3*size_1d);
for k = 0:N_visu-2 
    S_1D(k+1, k+1) = 4*k + 6; 
    M_1D(k+1, k+1) = 2/(2*k+1) + 2/(2*k+5);
    if k+2 <= N_visu-2 
        M_1D(k+1, k+3) = -2/(2*k+5); M_1D(k+3, k+1) = -2/(2*k+5);
    end
end
A_faible_visu = kron(M_1D, S_1D) + kron(S_1D, M_1D) + alpha * kron(M_1D, M_1D);

% Reconstruction Matrice Forte 
[xq_col, ~] = gauss_lobatto(N_visu+1); 
x_col = xq_col(2:end-1); 
B_1D = zeros(size_1d, size_1d); D_1D = zeros(size_1d, size_1d);
for k = 0:N_visu-2 
    [Lk, ~, Lk_pp] = legendre_eval(k, x_col); 
    [Lk2, ~, Lk2_pp] = legendre_eval(k+2, x_col);
    B_1D(:, k+1) = Lk - Lk2; D_1D(:, k+1) = Lk_pp - Lk2_pp;   
end
A_forte_visu = -kron(B_1D, D_1D) - kron(D_1D, B_1D) + alpha * kron(B_1D, B_1D);

% Affichage Comparatif 
figure('Name', 'Comparaison Allure Matrices', 'Position', [100, 100, 1200, 500]);

% Comparaison SPY (Structure des non-zéros)
subplot(1, 4, 1);
spy(A_faible_visu);
title(sprintf('Structure Faible\nRemplissage: %.1f%%', 100*nnz(A_faible_visu)/numel(A_faible_visu)));

subplot(1, 4, 2);
spy(A_forte_visu);
title(sprintf('Structure Forte\nRemplissage: %.1f%%', 100*nnz(A_forte_visu)/numel(A_forte_visu)));

% Comparaison IMAGESC (Valeurs et Symétrie)
subplot(1, 4, 3);
imagesc(A_faible_visu); colormap('jet'); colorbar;
title(sprintf('Valeurs Faible\nSymétrique: %d', issymmetric(A_faible_visu)));
axis square;

subplot(1, 4, 4);
imagesc(A_forte_visu); colormap('jet'); colorbar;
title(sprintf('Valeurs Forte\nSymétrique: %d', issymmetric(A_forte_visu)));
axis square;



% -------------------------------------------------------------------------
% FONCTIONS AUXILIAIRES
% -------------------------------------------------------------------------
function L = legendreP(n, x)
    if n == 0, L = ones(size(x)); return; end
    if n == 1, L = x; return; end
    L0 = ones(size(x)); L1 = x;
    for i = 1:n-1 
        L = ((2*i+1)*x.*L1 - i*L0)/(i+1); 
        L0 = L1; L1 = L;
    end
end

function [L, Lp, Lpp] = legendre_eval(n, x)
    L = zeros(length(x), n+1); Lp = zeros(length(x), n+1); Lpp = zeros(length(x), n+1);
    L(:, 1) = 1; if n >= 1, L(:, 2) = x; Lp(:, 2) = 1; end
    for k = 1:n-1
        L(:, k+2)   = ((2*k+1)*x.*L(:, k+1) - k*L(:, k)) / (k+1);
        Lp(:, k+2)  = ((2*k+1)*(L(:, k+1) + x.*Lp(:, k+1)) - k*Lp(:, k)) / (k+1);
        Lpp(:, k+2) = ((2*k+1)*(2*Lp(:, k+1) + x.*Lpp(:, k+1)) - k*Lpp(:, k)) / (k+1);
    end
    L = L(:, n+1); Lp = Lp(:, n+1); Lpp = Lpp(:, n+1);
end

function [x, w] = gauss_lobatto(Nq)
    x = cos(pi * (0:Nq-1) / (Nq-1))'; P = zeros(Nq, Nq); xold = 2;
    while max(abs(x - xold)) > eps
        xold = x; P(:,1) = 1; P(:,2) = x;
        for k = 2:Nq-1, P(:,k+1) = ( (2*k-1)*x.*P(:,k) - (k-1)*P(:,k-1) ) / k; end
        x = xold - ( x.*P(:,Nq) - P(:,Nq-1) ) ./ ( Nq*P(:,Nq) );
    end
    w = 2 ./ ( (Nq-1)*Nq*P(:,Nq).^2 );
end

function [u, dx_u, dy_u] = reconstruct_2D(C_mat, N, x_fine)
    [X_fine, Y_fine] = ndgrid(x_fine, x_fine);
    u = zeros(size(X_fine)); dx_u = zeros(size(X_fine)); dy_u = zeros(size(X_fine));
    for k = 0:N-2
        phi_k_x  = legendreP(k, X_fine) - legendreP(k+2, X_fine);
        phip_k_x = -(2*k+3) * legendreP(k+1, X_fine);
        for l = 0:N-2
            phi_l_y  = legendreP(l, Y_fine) - legendreP(l+2, Y_fine);
            phip_l_y = -(2*l+3) * legendreP(l+1, Y_fine);
            u = u + C_mat(k+1, l+1) * (phi_k_x .* phi_l_y);
            dx_u = dx_u + C_mat(k+1, l+1) * (phip_k_x .* phi_l_y);
            dy_u = dy_u + C_mat(k+1, l+1) * (phi_k_x .* phip_l_y);
        end
    end
end

function H1_err = calc_H1(u, dx, dy, u_ex, dx_ex, dy_ex, x_fine)
    err_L2_sq = (u - u_ex).^2; err_dx_sq = (dx - dx_ex).^2; err_dy_sq = (dy - dy_ex).^2;
    int_L2 = trapz(x_fine, trapz(x_fine, err_L2_sq, 2));
    int_dx = trapz(x_fine, trapz(x_fine, err_dx_sq, 2));
    int_dy = trapz(x_fine, trapz(x_fine, err_dy_sq, 2));
    H1_err = sqrt(int_L2 + int_dx + int_dy);
end

function [x, iter, res_hist] = resoudre_gcp(A, b, tol, max_iter, type_P)
    % Implémentation standard de l'algorithme du Gradient Conjugué Préconditionné
    n = length(b); x = zeros(n, 1); r = b - A * x;
    
    % Initialisation de l'historique des résidus
    res_hist = zeros(max_iter + 1, 1);
    res_hist(1) = norm(r); 
    
    % Choix et application de l'opérateur de préconditionnement Pz = r
    if strcmp(type_P, 'jacobi')
        d = diag(A); 
        solve_P = @(v) v ./ d; % Inversion triviale de la diagonale
    elseif strcmp(type_P, 'ssor')
        L_A = tril(A); 
        d = diag(A);
        % Résolution optimale du système L D^-1 L^T z = v via substitution
        solve_P = @(v) L_A' \ (d .* (L_A \ v));
    else
        solve_P = @(v) v; % Cas GC standard (P = Identité)
    end
    
    z = solve_P(r); p = z; rz_old = r' * z;
    
    for iter = 1:max_iter
        Ap = A * p; pAp = p' * Ap;
        if pAp == 0, break; end 
        
        alpha = rz_old / pAp;
        x = x + alpha * p;
        r = r - alpha * Ap; % Mise à jour du résidu
        
        % Sauvegarde de la norme du résidu
        res_hist(iter + 1) = norm(r);
        
        if norm(r) < tol, break; end % Critère d'arrêt
        
        z = solve_P(r);
        rz_new = r' * z;
        beta = rz_new / rz_old;
        p = z + beta * p; % Actualisation de la direction de descente
        rz_old = rz_new;
    end
    
    % Troncature du vecteur d'historique à la taille réelle
    res_hist = res_hist(1:iter+1);
end