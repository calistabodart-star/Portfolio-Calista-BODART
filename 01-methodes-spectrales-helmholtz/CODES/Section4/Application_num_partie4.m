% Résolution de l'équation différentielle -\Delta u + alpha*u = f sur [-1, 1]x[-1, 1] 
% avec conditions aux limites de Dirichlet u=0 sur les bords.
% Différences Finies (Ordre 2) vs Spectrale (Galerkin-Legendre)
% Gradient Conjugué (GC) brut vs Préconditionné (GCP-Jacobi, GCP-SSOR)
clear; clc; close all;

% -------------------------------------------------------------------------
% Paramètres et Fonctions de base

alpha = 1; 

% Définition des composantes 1D (X et Y) de la solution exacte
X  =  @(x) (x.^2 - 1) .* x.^6 .* log(x.^2 + (x==0));
Y  =  @(y) (y.^2 - 1) .* y.^6 .* log(y.^2 + (y==0));

% Dérivées premières analytiques
X_prime = @(x) (8*x.^7 - 6*x.^5) .* log(x.^2 + (x==0)) + 2*x.^7 - 2*x.^5;
Y_prime = @(y) (8*y.^7 - 6*y.^5) .* log(y.^2 + (y==0)) + 2*y.^7 - 2*y.^5;

% Dérivées secondes analytiques
X_second =  @(x) (56*x.^6 - 30*x.^4) .* log(x.^2 + (x==0)) + 30*x.^6 - 22*x.^4;
Y_second =  @(y) (56*y.^6 - 30*y.^4) .* log(y.^2 + (y==0)) + 30*y.^6 - 22*y.^4;

% Solution exacte 2D (Produit tensoriel) et construction du second membre f
u_exact = @(x, y) X(x) .* Y(y); 
f_exact = @(x, y) -(X_second(x).*Y(y) + X(x).*Y_second(y)) + alpha * u_exact(x, y);

% Maillage fin de référence pour l'évaluation numérique des erreurs continues
x_fine = linspace(-1, 1, 100)'; y_fine = linspace(-1, 1, 100)';
[X_fine, Y_fine] = meshgrid(x_fine, y_fine);
u_ex_fine = u_exact(X_fine, Y_fine);
u_ex_dx_fine = X_prime(X_fine) .* Y(Y_fine);
u_ex_dy_fine = X(X_fine) .* Y_prime(Y_fine);

% Espaces de discrétisation : valeurs de N (degrés des polynômes / nb de points)
N_spec_vals = 4:2:60; % Bridé à 60 pour limiter l'explosion de la mémoire 
N_df_vals   = 10:10:100;

% Pré-allocation des tableaux pour les métriques de la méthode Spectrale
err_spec_Linf_cg = zeros(size(N_spec_vals)); err_spec_H1_cg = zeros(size(N_spec_vals));
err_spec_Linf_jac= zeros(size(N_spec_vals)); err_spec_H1_jac= zeros(size(N_spec_vals));
err_spec_Linf_ssor=zeros(size(N_spec_vals)); err_spec_H1_ssor=zeros(size(N_spec_vals));

time_spec_cg=zeros(size(N_spec_vals)); time_spec_jac=zeros(size(N_spec_vals)); time_spec_ssor=zeros(size(N_spec_vals));
cond_spec_cg=zeros(size(N_spec_vals)); cond_spec_jac=zeros(size(N_spec_vals)); cond_spec_ssor=zeros(size(N_spec_vals));
iter_spec_cg=zeros(size(N_spec_vals)); iter_spec_jac=zeros(size(N_spec_vals)); iter_spec_ssor=zeros(size(N_spec_vals));

% Pré-allocation des tableaux pour les métriques Différences Finies 
err_df_Linf_cg=zeros(size(N_df_vals)); err_df_Linf_jac=zeros(size(N_df_vals)); err_df_Linf_ssor=zeros(size(N_df_vals));
time_df_cg=zeros(size(N_df_vals));     time_df_jac=zeros(size(N_df_vals));     time_df_ssor=zeros(size(N_df_vals));
cond_df_cg=zeros(size(N_df_vals));     cond_df_jac=zeros(size(N_df_vals));     cond_df_ssor=zeros(size(N_df_vals));
iter_df_cg=zeros(size(N_df_vals));     iter_df_jac=zeros(size(N_df_vals));     iter_df_ssor=zeros(size(N_df_vals));

% -------------------------------------------------------------------------
% Méthode de Galerkin 2D (Spectrale)
% -------------------------------------------------------------------------


disp('Début des calculs Spectraux...');
num_runs_spec = 10;  % Moyenne temporelle sur 5 itérations 

for idx = 1:length(N_spec_vals)
    N = N_spec_vals(idx);
    size_1d = N - 1; size_2d = size_1d^2; 
    
    % Assemblage des matrices 1D exactes (Rigidité S et Masse M) 
    S_1D = zeros(size_1d, size_1d); M_1D = zeros(size_1d, size_1d);
    for k = 0:N-2 
        S_1D(k+1, k+1) = 4*k + 6; 
        M_1D(k+1, k+1) = 2/(2*k+1) + 2/(2*k+5);
        if k+2 <= N-2, M_1D(k+1, k+3) = -2/(2*k+5); M_1D(k+3, k+1) = -2/(2*k+5); end
    end

    
    B = kron(M_1D, S_1D) + kron(S_1D, M_1D) + alpha * kron(M_1D, M_1D); % Tensorisation 2D via le produit de Kronecker (K_Laplacien + alpha * K_Masse)
    
    % Calcul du second membre 2D (F) via Quadrature
        N_quad = N + 2; 
        [xq, wq] = gauss_lobatto(N_quad);
        
        % Pré-évaluation des fonctions analytiques sur les points de quadrature
        X_q = X(xq); X_sec_q = X_second(xq);
        Y_q = Y(xq); Y_sec_q = Y_second(xq);

        F = zeros(size_1d, size_1d);
        for k = 0:N-2
            % Évaluation vectorisée des fonctions de base aux points de quadrature
            phi_k_q = legendreP(k, xq) - legendreP(k+2, xq);
            
            % Intégration algébrique 1D sur X
            val_X     = sum(wq .* X_q .* phi_k_q);
            val_X_sec = sum(wq .* X_sec_q .* phi_k_q);

            for l = 0:N-2
                phi_l_q = legendreP(l, xq) - legendreP(l+2, xq);
                
                % Intégration algébrique 1D sur Y
                val_Y     = sum(wq .* Y_q .* phi_l_q);
                val_Y_sec = sum(wq .* Y_sec_q .* phi_l_q);

                % Assemblage par produit tensoriel
                F(k+1, l+1) = -(val_X_sec * val_Y + val_X * val_Y_sec) + alpha * (val_X * val_Y);
            end
        end
    F_vec = reshape(F, [size_2d, 1]); % Vectorisation pour le système linéaire
    
    %  Calcul des Conditionnements des opérateurs 
    cond_spec_cg(idx) = cond(B); % Matrice non préconditionnée

    % Préconditionneur de Jacobi (Diagonale)
    P_jac = diag(diag(B));
    cond_spec_jac(idx) = cond(P_jac \ B);

    % Préconditionneur SSOR (Gauss-Seidel Symétrique)
    L_B = tril(B); % Partie triangulaire inférieure
    P_ssor = L_B * diag(1./diag(B)) * L_B'; % Structure symétrisée
    cond_spec_ssor(idx) = cond(P_ssor \ B);
    
    tol_spec = 1e-12; max_it = 2000;
    
    % Résolution itérative et chronométrage
    tic; for r=1:num_runs_spec, [c_cg, it, ~] = resoudre_gcp(B, F_vec, tol_spec, max_it, 'none'); end
    time_spec_cg(idx) = toc/num_runs_spec; iter_spec_cg(idx) = it;
    
    tic; for r=1:num_runs_spec, [c_jac, it, ~] = resoudre_gcp(B, F_vec, tol_spec, max_it, 'jacobi'); end
    time_spec_jac(idx) = toc/num_runs_spec;  iter_spec_jac(idx) = it;
    
    tic; for r=1:num_runs_spec, [c_ssor, it, ~] = resoudre_gcp(B, F_vec, tol_spec, max_it, 'ssor'); end
    time_spec_ssor(idx) = toc/num_runs_spec;  iter_spec_ssor(idx) = it;

    % Évaluation des erreurs d'approximation L_inf et H^1 
    [err_spec_Linf_cg(idx), err_spec_H1_cg(idx)]     = calc_err_spec(c_cg, N, X_fine, Y_fine, u_ex_fine, u_ex_dx_fine, u_ex_dy_fine, x_fine, y_fine);
    [err_spec_Linf_jac(idx), err_spec_H1_jac(idx)]   = calc_err_spec(c_jac, N, X_fine, Y_fine, u_ex_fine, u_ex_dx_fine, u_ex_dy_fine, x_fine, y_fine);
    [err_spec_Linf_ssor(idx), err_spec_H1_ssor(idx)] = calc_err_spec(c_ssor, N, X_fine, Y_fine, u_ex_fine, u_ex_dx_fine, u_ex_dy_fine, x_fine, y_fine);
end



% ------------------------------------------------------------------------
% Méthode des différences finies 2D
% ------------------------------------------------------------------------


disp('Début des calculs Différences Finies...');
num_runs_df = 10; % On moyenne sur 10 itérations

for idx = 1:length(N_df_vals)
    N_df = N_df_vals(idx);
    size_1d = N_df - 1; size_2d = size_1d^2; 
    h = 2 / N_df; % Pas d'espace
    
    % Maillage interne (points où la solution est inconnue)
    x_df = linspace(-1, 1, N_df+1)'; x_int = x_df(2:end-1); 
    [X_int, Y_int] = meshgrid(x_int, x_int); 
    
    % Assemblage de la matrice creuse 2D
    e = ones(size_1d, 1);
    % Matrice tridiagonale 1D pour l'opérateur de dérivée seconde (-u'')
    T_1D = spdiags([-e, 2*e, -e], [-1, 0, 1], size_1d, size_1d) / h^2;
    I_1D = speye(size_1d); 

    % Matrice Laplacien 2D par somme de produits de Kronecker
    A_df = kron(I_1D, T_1D) + kron(T_1D, I_1D) + alpha * speye(size_2d);
    
    % Évaluation exacte du second membre aux nœuds du maillage
    b_df = f_exact(X_int, Y_int); b_vec = b_df(:); 
    u_ex_int = u_exact(X_int, Y_int);
    
    % Calcul des Conditionnements (Utilisation de condest pour matrices creuses)
    cond_df_cg(idx) = condest(A_df); 


    D_inv = spdiags(1./diag(A_df), 0, size_2d, size_2d);
    cond_df_jac(idx) = condest(D_inv * A_df); 
    
    L_df = tril(A_df);
    D_diag = spdiags(diag(A_df), 0, size_2d, size_2d);
    try
        % On force la résolution explicite pour évaluer le conditionnement SSOR
        P_inv_A_df = L_df' \ (D_diag * (L_df \ A_df));
        cond_df_ssor(idx) = condest(P_inv_A_df);
    catch
        cond_df_ssor(idx) = NaN; % Sécurité si le conditionnement diverge
    end
    
    tol_df = 1e-10; max_it = 2000;
    
    % Résolution itérative et chronométrage
    tic; for r=1:num_runs_df, [u_cg, it, ~] = resoudre_gcp(A_df, b_vec, tol_df, max_it, 'none'); end
    time_df_cg(idx) = toc/num_runs_df; iter_df_cg(idx) = it;
    
    tic; for r=1:num_runs_df, [u_jac, it, ~] = resoudre_gcp(A_df, b_vec, tol_df, max_it, 'jacobi'); end
    time_df_jac(idx) = toc/num_runs_df; iter_df_jac(idx) = it;
    
    tic; for r=1:num_runs_df, [u_ssor, it, ~] = resoudre_gcp(A_df, b_vec, tol_df, max_it, 'ssor'); end
    time_df_ssor(idx) = toc/num_runs_df; iter_df_ssor(idx) = it;

    % Évaluation de l'erreur (Norme L_inf discrète)
    err_df_Linf_cg(idx)  = max(abs(reshape(u_cg, [size_1d, size_1d]) - u_ex_int), [], 'all');
    err_df_Linf_jac(idx) = max(abs(reshape(u_jac, [size_1d, size_1d]) - u_ex_int), [], 'all');
    err_df_Linf_ssor(idx)= max(abs(reshape(u_ssor, [size_1d, size_1d]) - u_ex_int), [], 'all');
end




% -------------------------------------------------------------------------
% Analyse de la convergence par itération

disp('Génération de l''historique de convergence par itération...');

% Extraction du vecteur résidu pour le plus grand système DF étudié
[~, ~, res_hist_df_cg]   = resoudre_gcp(A_df, b_vec, 1e-10, 2000, 'none');
[~, ~, res_hist_df_jac]  = resoudre_gcp(A_df, b_vec, 1e-10, 2000, 'jacobi');
[~, ~, res_hist_df_ssor] = resoudre_gcp(A_df, b_vec, 1e-10, 2000, 'ssor');

% Extraction du vecteur résidu pour le plus grand système Spectral étudié
[~, ~, res_hist_spec_cg]   = resoudre_gcp(B, F_vec, 1e-12, 2000, 'none');
[~, ~, res_hist_spec_jac]  = resoudre_gcp(B, F_vec, 1e-12, 2000, 'jacobi');
[~, ~, res_hist_spec_ssor] = resoudre_gcp(B, F_vec, 1e-12, 2000, 'ssor');

disp('Calculs terminés. Génération des figures...');

% -------------------------------------------------------------------------
% Affichage des résultats

% Le nombre de degrés de liberté (DOF) global en 2D est la taille (N-1)^2
DOF_df = (N_df_vals - 1).^2;   
DOF_spec = (N_spec_vals - 1).^2;

% Figure 1 : Comparaison des Itérations 
figure('Name', 'Itérations GC vs GCP', 'Position', [100, 100, 1000, 450]);


plot(DOF_df, iter_df_cg, '--ob', 'LineWidth', 1.5); hold on;
plot(DOF_df, iter_df_jac, '--sg', 'LineWidth', 1.5);
plot(DOF_df, iter_df_ssor, '--dr', 'LineWidth', 1.5);
plot(DOF_spec, iter_spec_cg, '-ob', 'LineWidth', 1.5); 
plot(DOF_spec, iter_spec_jac, '-sg', 'LineWidth', 1.5);
plot(DOF_spec, iter_spec_ssor, '-dr', 'LineWidth', 1.5);
grid on; xlabel('Degrés de liberté'); ylabel('Nombre d''itérations');
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
title('Nombre d''itérations en fonction de la taille du système');
lgd=legend('GC (Sans précond.) df', 'GCP (Jacobi) df', 'GCP (SSOR) df','GC (Sans précond.) spec.', 'GCP (Jacobi) spec.', 'GCP (SSOR) spec.', 'Location', 'northeast');
fontsize(lgd,15,'points');


% Figure 2 : Comparaison des Temps CPU 
figure('Name', 'Temps CPU GC vs GCP', 'Position', [150, 150, 1000, 450]);

plot(DOF_df, time_df_cg, '--ob', 'LineWidth', 1.5); hold on;
plot(DOF_df, time_df_jac, '--sg', 'LineWidth', 1.5);
plot(DOF_df, time_df_ssor, '--dr', 'LineWidth', 1.5);
plot(DOF_spec, time_spec_cg, '-ob', 'LineWidth', 1.5); 
plot(DOF_spec, time_spec_jac, '-sg', 'LineWidth', 1.5);
plot(DOF_spec, time_spec_ssor, '-dr', 'LineWidth', 1.5);
grid on; 
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
xlabel('Degrés de liberté'); ylabel('Temps (s)');
title('Temps de calcul (CPU) en fonction de la taille du système');
lgd=legend('GC (Sans précond.) df', 'GCP (Jacobi) df', 'GCP (SSOR) df','GC (Sans précond.) spec.', 'GCP (Jacobi) spec.', 'GCP (SSOR) spec.', 'Location', 'northeast');
fontsize(lgd,15,'points');




%  Figure 3 : Erreur en fonction de la taille du système 
figure('Name', 'Erreur vs Taille Systeme', 'Position', [50, 50, 1100, 500]);

loglog(DOF_df, err_df_Linf_cg, '--o', DOF_df, err_df_Linf_jac, '--s', DOF_df, err_df_Linf_ssor, '--d', 'LineWidth', 1.5); hold on;
loglog(DOF_spec, err_spec_Linf_cg, '-ob', DOF_spec, err_spec_H1_cg, '--ob', ...
       DOF_spec, err_spec_Linf_jac, '-sg', DOF_spec, err_spec_H1_jac, '--sg', ...
       DOF_spec, err_spec_Linf_ssor, '-dr', DOF_spec, err_spec_H1_ssor, '--dr', 'LineWidth', 1.5);
grid on; 
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
xlabel('Degrés de liberté'); ylabel('Erreur'); title('Erreur en fonction de la taille du système');
lgd=legend('GC df', 'GCP (Jacobi) df', 'GCP (SSOR)df','GC L^\infty spec.', 'GC H^1 spec.', 'GCP Jacobi L^\infty spec.', 'GCP Jacobi H^1 spec.', 'GCP SSOR L^\infty spec.', 'GCP SSOR H^1 spec.', 'Location', 'southwest');
fontsize(lgd,15,'points');




%  Figure 4 : Erreur en fonction du Temps CPU 
figure('Name', 'Erreur vs Temps CPU', 'Position', [100, 100, 1100, 500]);

loglog(time_df_cg, err_df_Linf_cg, '--o', time_df_jac, err_df_Linf_jac, '--s', time_df_ssor, err_df_Linf_ssor, '--d', 'LineWidth', 1.5); hold on;
loglog(time_spec_cg, err_spec_Linf_cg, '-o', time_spec_jac, err_spec_Linf_jac, '-s', time_spec_ssor, err_spec_Linf_ssor, '-d', 'LineWidth', 1.5);
grid on; 
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
xlabel('Temps CPU (secondes)'); ylabel('Erreur L^\infty'); title('Temps de calcul (CPU) en fonction de l''erreur');
lgd=legend('GC df', 'GCP (Jacobi) df', 'GCP (SSOR) df','GC spec.', 'GCP (Jacobi) spec.', 'GCP (SSOR) spec.', 'Location', 'northeast');
fontsize(lgd,15,'points');




% Figure 5 : Conditionnement des matrices
figure('Name', 'Conditionnement Matrices', 'Position', [150, 150, 1100, 500]);

loglog(DOF_df, cond_df_cg, '--ob', DOF_df, cond_df_jac, '--sg', DOF_df, cond_df_ssor, '--dr', 'LineWidth', 1.5); hold on;
loglog(DOF_spec, cond_spec_cg, '-ob', DOF_spec, cond_spec_jac, '-sg', DOF_spec, cond_spec_ssor, '-dr', 'LineWidth', 1.5);
grid on; 
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
xlabel('Degrés de liberté'); ylabel('\kappa(P^{-1}A)'); title('Conditionnement en fonction de la taille du système');
lgd=legend('GC (A_df brute) df', 'GCP (Jacobi) df', 'GCP (SSOR) df','GC (B brute) spec.', 'GCP (Jacobi) spec.', 'GCP (SSOR) spec.', 'Location', 'northwest');
fontsize(lgd,15,'points');



% Figure 6 : Historique de convergence des résidus ----
figure('Name', 'Convergence par iteration', 'Position', [250, 250, 1100, 500]);

semilogy(0:length(res_hist_df_cg)-1, res_hist_df_cg, '--b', 'LineWidth', 1.5); hold on;
semilogy(0:length(res_hist_df_jac)-1, res_hist_df_jac, '--g', 'LineWidth', 1.5);
semilogy(0:length(res_hist_df_ssor)-1, res_hist_df_ssor, '--r', 'LineWidth', 1.5);
semilogy(0:length(res_hist_spec_cg)-1, res_hist_spec_cg, '-b', 'LineWidth', 1.5);
semilogy(0:length(res_hist_spec_jac)-1, res_hist_spec_jac, '-g', 'LineWidth', 1.5);
semilogy(0:length(res_hist_spec_ssor)-1, res_hist_spec_ssor, '-r', 'LineWidth', 1.5);
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
xlabel('Nombre d''itérations'); 
ylabel('Norme du résidu ||r_k||'); 
title(['Résidu en fonction du nombre d''itérations ']);
lgd=legend('GC df', 'GCP (Jacobi) df', 'GCP (SSOR) df','GC spec.', 'GCP (Jacobi) spec.', 'GCP (SSOR) spec.', 'Location', 'northeast');
fontsize(lgd,15,'points');

% -------------------------------------------------------------------------
% Fonctions auxiliaires

function [err_Linf, err_H1] = calc_err_spec(c_vec, N, X_fine, Y_fine, u_ex_fine, u_ex_dx_fine, u_ex_dy_fine, x_fine, y_fine)
    % Reconstruit la solution spectrale 2D sur un maillage fin et calcule 
    % les erreurs continues en norme L_inf et norme H^1.
    size_1d = N - 1;
    c_mat = reshape(c_vec, [size_1d, size_1d]);
    u_approx = zeros(size(X_fine));
    up_x_approx = zeros(size(X_fine));
    up_y_approx = zeros(size(X_fine));
    
    % Combinaison linéaire des polynômes de base \phi_k = L_k - L_{k+2}
    for k = 0:N-2
        phi_k_x  = legendreP(k, X_fine) - legendreP(k+2, X_fine);
        phip_k_x = -(2*k+3) * legendreP(k+1, X_fine);
        for l = 0:N-2
            phi_l_y  = legendreP(l, Y_fine) - legendreP(l+2, Y_fine);
            phip_l_y = -(2*l+3) * legendreP(l+1, Y_fine);
            
            coeff = c_mat(k+1, l+1);
            u_approx    = u_approx    + coeff * (phi_k_x .* phi_l_y);
            up_x_approx = up_x_approx + coeff * (phip_k_x .* phi_l_y);
            up_y_approx = up_y_approx + coeff * (phi_k_x .* phip_l_y);
        end
    end
    
    % Erreur maximale
    err_Linf = max(abs(u_approx(:) - u_ex_fine(:)));

    % Calcul des intégrales via la méthode des trapèzes pour la norme H^1
    err_L2_sq = (u_approx - u_ex_fine).^2;
    err_dx_sq = (up_x_approx - u_ex_dx_fine).^2;
    err_dy_sq = (up_y_approx - u_ex_dy_fine).^2;
    
    int_L2 = trapz(y_fine, trapz(x_fine, err_L2_sq, 2));
    int_dx = trapz(y_fine, trapz(x_fine, err_dx_sq, 2));
    int_dy = trapz(y_fine, trapz(x_fine, err_dy_sq, 2));
    err_H1 = sqrt(int_L2 + int_dx + int_dy);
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

function [x, w] = gauss_lobatto(Nq)
    % Calcule les noeuds (x) et les poids (w) de la quadrature 
    % de Gauss-Lobatto-Legendre sur le domaine [-1, 1]
    
    x = cos(pi * (0:Nq-1) / (Nq-1))'; 
    P = zeros(Nq, Nq);
    xold = 2;
    
    while max(abs(x - xold)) > eps
        xold = x;
        P(:,1) = 1;    
        P(:,2) = x;
        for k = 2:Nq-1
            P(:,k+1) = ( (2*k-1)*x.*P(:,k) - (k-1)*P(:,k-1) ) / k;
        end
        x = xold - ( x.*P(:,Nq) - P(:,Nq-1) ) ./ ( Nq*P(:,Nq) );
    end
    
    w = 2 ./ ( (Nq-1)*Nq*P(:,Nq).^2 );
end

function L = legendreP(n, x)
% Génération des polynômes de Legendre
    if n == 0, L = ones(size(x)); return; end
    if n == 1, L = x; return; end
    L0 = ones(size(x)); L1 = x;
    for i = 1:n-1 
        L = ((2*i+1)*x.*L1 - i*L0)/(i+1); 
        L0 = L1; L1 = L;
    end
end