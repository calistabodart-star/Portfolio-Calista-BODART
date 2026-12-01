% =========================================================================
% Résolution de l'équation différentielle -u'' + alpha*u = f sur [-1, 1] 
% Collocation Spectrale Forte 1D vs Différences Finies 1D
% =========================================================================
clear; clc; close all;

% -------------------------------------------------------------------------
% Paramètres et Fonctions de base
alpha = 1; 

% Conditions aux limites
a = -1; % u(-1) = a
b = 3;  % u(1) = b

% Solution exacte C-infini et ses dérivées
u_exact_Cinf = @(x) sin(3*pi*x) + 2*x + 1; 
u_prime_exact_Cinf = @(x) 3*pi*cos(3*pi*x) + 2; 
u_second_exact_Cinf = @(x) -9*pi^2*sin(3*pi*x);
f_Cinf = @(x) -u_second_exact_Cinf(x) + alpha .* u_exact_Cinf(x); 

% Solution exacte C^5 et ses dérivées
u_exact_C5 = @(x) x.^5 .* abs(x) + x + 1;
u_prime_exact_C5 = @(x) 6 * x.^4 .* abs(x) + 1; 
u_second_exact_C5 = @(x) 30 * x.^3 .* abs(x);
f_C5 = @(x) -u_second_exact_C5(x) + alpha .* u_exact_C5(x);

% Relèvement affine u_0(x) satisfaisant les conditions aux bords
u_0 = @(x) ((b - a)/2) * x + (a + b)/2;
u_prime_0 = (b - a)/2; % Dérivée constante

% Grille de référence fine pour le calcul de l'erreur Linf
x_fine = linspace(-1, 1, 1000)'; 
u_ex_fine_Cinf = u_exact_Cinf(x_fine); 
u_ex_fine_C5   = u_exact_C5(x_fine); 

% Tailles des systèmes étudiés
N_spec_vals = 4:2:200;  
err_spec_Linf_Cinf = zeros(size(N_spec_vals)); 
err_spec_Linf_C5   = zeros(size(N_spec_vals)); 
err_spec_H1_Cinf   = zeros(size(N_spec_vals)); 
err_spec_H1_C5     = zeros(size(N_spec_vals)); 
time_spec          = zeros(size(N_spec_vals)); 
cond_spec          = zeros(size(N_spec_vals)); 

N_df_vals = 10:10:600; 
err_df_Cinf = zeros(size(N_df_vals)); 
err_df_C5   = zeros(size(N_df_vals)); 
time_df     = zeros(size(N_df_vals)); 
cond_df     = zeros(size(N_df_vals)); 

% -------------------------------------------------------------------------
% Méthode Spectrale : Collocation Forte
% -------------------------------------------------------------------------
disp('Début des calculs spectraux (Collocation Forte)...');
num_runs_spec = 100; % Moyennage temporel

for idx = 1:length(N_spec_vals)
    N = N_spec_vals(idx); 
    size_mat = N - 1; 
    
    tic; 
    for run = 1:num_runs_spec
        [xq, wq] = gauss_lobatto(N+1);
        x_col = xq(2:end-1); 
        
        A_col = zeros(size_mat, size_mat);
        
        F_col_Cinf = f_Cinf(x_col) - alpha * u_0(x_col);
        F_col_C5   = f_C5(x_col)   - alpha * u_0(x_col);
        
        for k = 0:N-2 
            [Lk, ~, Lk_pp] = legendre_eval(k, x_col);
            [Lk2, ~, Lk2_pp] = legendre_eval(k+2, x_col);
            
            phi_k = Lk - Lk2;
            phi_k_pp = Lk_pp - Lk2_pp;
            A_col(:, k+1) = -phi_k_pp + alpha * phi_k;
        end
    
        [L, U, P] = lu(A_col);
        Y = L \ (P * [F_col_Cinf, F_col_C5]); 
        C_matrix = U \ Y;
    end
    time_spec(idx) = toc / num_runs_spec;
    cond_spec(idx) = cond(A_col);
    
    c_Cinf = C_matrix(:, 1);
    c_C5   = C_matrix(:, 2);
    
    % Reconstruction L-infini
    v_approx_Cinf = zeros(size(x_fine)); 
    v_approx_C5   = zeros(size(x_fine)); 
    for k = 0:N-2 
        [Lk, ~, ~] = legendre_eval(k, x_fine);
        [Lk2, ~, ~] = legendre_eval(k+2, x_fine);
        v_approx_Cinf = v_approx_Cinf + c_Cinf(k+1) * (Lk - Lk2); 
        v_approx_C5   = v_approx_C5   + c_C5(k+1) * (Lk - Lk2); 
    end
    err_spec_Linf_Cinf(idx) = max(abs(v_approx_Cinf + u_0(x_fine) - u_ex_fine_Cinf)); 
    err_spec_Linf_C5(idx)   = max(abs(v_approx_C5   + u_0(x_fine) - u_ex_fine_C5)); 

    % Reconstruction H1 exacte
    v_full_Cinf  = zeros(size(xq)); v_full_C5    = zeros(size(xq)); 
    dv_full_Cinf = zeros(size(xq)); dv_full_C5   = zeros(size(xq)); 
    
    for k = 0:N-2 
        [Lk_f, Lkp_f, ~] = legendre_eval(k, xq);
        [Lk2_f, Lk2p_f, ~] = legendre_eval(k+2, xq);
        phi_k = Lk_f - Lk2_f; phi_k_p = Lkp_f - Lk2p_f;
        
        v_full_Cinf  = v_full_Cinf  + c_Cinf(k+1) * phi_k;
        v_full_C5    = v_full_C5    + c_C5(k+1) * phi_k;
        dv_full_Cinf = dv_full_Cinf + c_Cinf(k+1) * phi_k_p;
        dv_full_C5   = dv_full_C5   + c_C5(k+1) * phi_k_p;
    end
    
    err_u_Cinf  = (v_full_Cinf + u_0(xq)) - u_exact_Cinf(xq);
    err_du_Cinf = (dv_full_Cinf + u_prime_0) - u_prime_exact_Cinf(xq);
    err_u_C5  = (v_full_C5 + u_0(xq)) - u_exact_C5(xq);
    err_du_C5 = (dv_full_C5 + u_prime_0) - u_prime_exact_C5(xq);
    
    err_spec_H1_Cinf(idx) = sqrt(sum(wq .* (err_u_Cinf.^2 + err_du_Cinf.^2)));
    err_spec_H1_C5(idx)   = sqrt(sum(wq .* (err_u_C5.^2 + err_du_C5.^2)));
end

% ------------------------------------------------------------------------
% Méthode des Différences Finies
% ------------------------------------------------------------------------
disp('Début des calculs différences finies...');
for idx = 1:length(N_df_vals) 
    N_df = N_df_vals(idx); size_mat = N_df - 1; h = 2 / N_df; 
    x_df = linspace(-1, 1, N_df+1)'; x_int = x_df(2:end-1); 
    
    num_runs_df = 100; tic; 
    for iter = 1:num_runs_df
        main_diag = (2/h^2 + alpha) * ones(size_mat, 1); 
        off_diag  = (-1/h^2) * ones(size_mat-1, 1); 
        A_df = spdiags([[0; off_diag], main_diag, [off_diag; 0]], [-1, 0, 1], size_mat, size_mat);
    
        b_df_Cinf = f_Cinf(x_int); b_df_Cinf(1) = b_df_Cinf(1) + a / h^2; b_df_Cinf(end) = b_df_Cinf(end) + b / h^2;
        b_df_C5 = f_C5(x_int); b_df_C5(1) = b_df_C5(1) + a / h^2; b_df_C5(end) = b_df_C5(end) + b / h^2;
    
        u_int_Cinf = resoudre_thomas(main_diag, off_diag, off_diag, b_df_Cinf); 
        u_int_C5   = resoudre_thomas(main_diag, off_diag, off_diag, b_df_C5); 
    end
    time_df(idx) = toc/num_runs_df; cond_df(idx) = condest(A_df); 
    
    err_df_Cinf(idx) = max(abs(u_int_Cinf - u_exact_Cinf(x_int))); 
    err_df_C5(idx)   = max(abs(u_int_C5 - u_exact_C5(x_int))); 
end
disp('Calculs terminés. Génération des figures...');

% -------------------------------------------------------------------------
% Analyse des taux de convergence locaux
% -------------------------------------------------------------------------
N_mid_df = (N_df_vals(1:end-1) + N_df_vals(2:end))/2 - 1;
taux_local_df_Cinf = -diff(log(err_df_Cinf)) ./ diff(log(N_df_vals - 1));
taux_local_df_C5   = -diff(log(err_df_C5))   ./ diff(log(N_df_vals - 1));

% Taux H1 spec C5
valid_spec_H1_C5 = err_spec_H1_C5 > 1e-12; 
N_valid_H1_C5 = N_spec_vals(valid_spec_H1_C5) - 1;
err_valid_H1_C5 = err_spec_H1_C5(valid_spec_H1_C5);
if length(err_valid_H1_C5) >= 2
    taux_local_spec_H1_C5 = -diff(log(err_valid_H1_C5)) ./ diff(log(N_valid_H1_C5));
    N_mid_spec_H1_C5 = (N_valid_H1_C5(1:end-1) + N_valid_H1_C5(2:end))/2;
end

% Taux L-inf spec
valid_spec_Cinf = err_spec_Linf_Cinf > 1e-13; 
N_valid_Cinf = N_spec_vals(valid_spec_Cinf) - 1;
err_valid_Cinf = err_spec_Linf_Cinf(valid_spec_Cinf);
if length(err_valid_Cinf) >= 2
    taux_local_spec_Cinf = -diff(log(err_valid_Cinf)) ./ diff(log(N_valid_Cinf));
    N_mid_spec_Cinf = (N_valid_Cinf(1:end-1) + N_valid_Cinf(2:end))/2;
end

valid_spec_C5 = err_spec_Linf_C5 > 1e-13; 
N_valid_C5 = N_spec_vals(valid_spec_C5) - 1;
err_valid_C5 = err_spec_Linf_C5(valid_spec_C5);
if length(err_valid_C5) >= 2
    taux_local_spec_C5 = -diff(log(err_valid_C5)) ./ diff(log(N_valid_C5));
    N_mid_spec_C5 = (N_valid_C5(1:end-1) + N_valid_C5(2:end))/2;
end

% -------------------------------------------------------------------------
% Affichage des résultats graphiques
% -------------------------------------------------------------------------
% Figure 1 : Convergence Linf & H1
figure('Name', 'Convergence', 'Position', [100, 100, 850, 650]); 
ref_N = N_df_vals - 1; 
ref_pente_2 = (err_df_Cinf(1) * ref_N(1)^2) ./ (ref_N.^2);

% Différences Finies (Bleu)
loglog(N_df_vals-1, err_df_Cinf, '--ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on; 
loglog(N_df_vals-1, err_df_C5, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); 

% Spectral L-inf (Rouge)
loglog(N_spec_vals-1, err_spec_Linf_Cinf, '--sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(N_spec_vals-1, err_spec_Linf_C5, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Spectral H1 (Vert) 
loglog(N_spec_vals-1, err_spec_H1_Cinf, '--^g', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');
loglog(N_spec_vals-1, err_spec_H1_C5, '-^g', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');

loglog(ref_N, ref_pente_2, ':k', 'LineWidth', 2); 
grid on; ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
ax.GridLineStyle = ':'; ax.XMinorGrid = 'on'; ax.YMinorGrid = 'on';
xlabel('Taille du système linéaire (N-1 variables)'); ylabel('Erreur'); 
title('Convergence Collocation vs DF (Normes L^\infty et H^1)'); 
lgd=legend('DF L^\infty - C^\infty', 'DF L^\infty - C^5', ...
       'Colloc L^\infty - C^\infty', 'Colloc L^\infty - C^5', ...
       'Colloc H^1 - C^\infty', 'Colloc H^1 - C^5', ...
       'Pente O(N^{-2})', 'Location', 'southwest');
fontsize(lgd,15,'points')

% Figure 2 : Temps et conditionnement 
figure('Name', 'Performances', 'Position', [150, 150, 1000, 400]);
subplot(1, 2, 1);
plot(N_df_vals-1, time_df, '-ob', 'LineWidth', 1.5); hold on;
plot(N_spec_vals-1, time_spec, '-sr', 'LineWidth', 1.5);
grid on; set(gca, 'YScale', 'log');
xlabel('Degrés de liberté (Taille N)'); ylabel('Temps (secondes)');
title('Temps de calcul CPU (Assemblage + Résolution)');
legend('Différences Finies', 'Collocation Spectrale', 'Location', 'northwest');
subplot(1, 2, 2);
loglog(N_df_vals-1, cond_df, '-ob', 'LineWidth', 1.5); hold on;
loglog(N_spec_vals-1, cond_spec, '-sr', 'LineWidth', 1.5);
grid on; ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes  
ax.GridLineStyle = ':';
xlabel('Degrés de liberté (Taille N)'); ylabel('\kappa(A)');
title('Conditionnement des matrices');
lgd=legend('Différences Finies', 'Collocation Spectrale', 'Location', 'northwest');
fontsize(lgd,15,'points')


% Figure 3 : Efficacité (L-inf & H1)
figure('Name', 'Efficacite', 'Position', [200, 200, 750, 600]);
% DF
loglog(time_df, err_df_Cinf, '--ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
loglog(time_df, err_df_C5, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
% Spectral L-inf
loglog(time_spec, err_spec_Linf_Cinf, '--sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(time_spec, err_spec_Linf_C5, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
% Spectral H1 
loglog(time_spec, err_spec_H1_Cinf, '--^g', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');
loglog(time_spec, err_spec_H1_C5, '-^g', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');

grid on; ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
ax.GridLineStyle = ':'; ax.XMinorGrid = 'on'; ax.YMinorGrid = 'on';
xlabel('Temps de calcul CPU (secondes)'); ylabel('Erreur d''approximation');
title('Profil d''efficacité : Erreur vs Temps CPU');
lgd=legend('DF L^\infty - C^\infty', 'DF L^\infty - C^5', ...
       'Colloc L^\infty - C^\infty', 'Colloc L^\infty - C^5', ...
       'Colloc H^1 - C^\infty', 'Colloc H^1 - C^5', 'Location', 'southwest');
fontsize(lgd,15,'points')

% Figure 4 : Taux local de convergence (L-inf & H1)
figure('Name', 'Taux local', 'Position', [250, 250, 850, 550]);

% Paramètre de lissage par moyenne glissante pour atténuer le bruit numérique
fenetre = 3;

plot(N_mid_df, taux_local_df_Cinf, '--ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;
plot(N_mid_df, taux_local_df_C5, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
max_y_axis = max([taux_local_df_Cinf, taux_local_df_C5]);

% L-inf Spec (avec lissage)
if exist('taux_local_spec_C5', 'var')
    taux_spec_C5_lisse = movmean(taux_local_spec_C5, fenetre);
    plot(N_mid_spec_C5, taux_spec_C5_lisse, '-r', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
    max_y_axis = max(max_y_axis, max(taux_spec_C5_lisse));
end

% H1 Spec (avec lissage)
if exist('taux_local_spec_H1_C5', 'var')
    taux_spec_H1_C5_lisse = movmean(taux_local_spec_H1_C5, fenetre);
    plot(N_mid_spec_H1_C5, taux_spec_H1_C5_lisse, '-g', 'LineWidth', 1.5, 'MarkerFaceColor', 'g');
    max_y_axis = max(max_y_axis, max(taux_spec_H1_C5_lisse));
end

% L-inf Spec C-infini (pas de lissage nécessaire)
if exist('taux_local_spec_Cinf', 'var')
    plot(N_mid_spec_Cinf, taux_local_spec_Cinf, '--sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
end

yline(2, '--k', 'Ordre DF (=2)', 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');
if exist('taux_local_spec_C5', 'var')
    yline(6, ':r', 'Ordre asympt. Spéc. L^\infty C^5 (=6)', 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');
end
if exist('taux_local_spec_H1_C5', 'var')
    yline(5, ':g', 'Ordre asympt. Spéc. H^1 C^5 (=5)', 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');
end

grid on; ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
ax.GridLineStyle = ':';
xlabel('Taille du système (N)'); ylabel('Taux de convergence local (Ordre p)');
title('Évolution du taux de convergence en fonction de N (Lissage appliqué)');
lgd=legend('DF L^\infty - C^\infty', 'DF L^\infty - C^5', ...
       'Colloc L^\infty - C^5 (lissée)', 'Colloc H^1 - C^5 (lissée)', ...
       'Colloc L^\infty - C^\infty', 'Location', 'northwest');
fontsize(lgd,15,'points')
ylim([0, max_y_axis + 4]);

% -------------------------------------------------------------------------
% Fonctions auxiliaires
% -------------------------------------------------------------------------
function [L, Lp, Lpp] = legendre_eval(n, x)
    L = zeros(length(x), n+1); Lp = zeros(length(x), n+1); Lpp = zeros(length(x), n+1);
    L(:, 1) = 1; 
    if n >= 1
        L(:, 2) = x; Lp(:, 2) = 1;
    end
    for k = 1:n-1
        L(:, k+2)   = ((2*k+1)*x.*L(:, k+1) - k*L(:, k)) / (k+1);
        Lp(:, k+2)  = ((2*k+1)*(L(:, k+1) + x.*Lp(:, k+1)) - k*Lp(:, k)) / (k+1);
        Lpp(:, k+2) = ((2*k+1)*(2*Lp(:, k+1) + x.*Lpp(:, k+1)) - k*Lpp(:, k)) / (k+1);
    end
    L = L(:, n+1); Lp = Lp(:, n+1); Lpp = Lpp(:, n+1);
end

function [x, w] = gauss_lobatto(Nq)
    x = cos(pi * (0:Nq-1) / (Nq-1))'; 
    P = zeros(Nq, Nq); xold = 2;
    while max(abs(x - xold)) > eps
        xold = x; P(:,1) = 1; P(:,2) = x;
        for k = 2:Nq-1
            P(:,k+1) = ( (2*k-1)*x.*P(:,k) - (k-1)*P(:,k-1) ) / k;
        end
        x = xold - ( x.*P(:,Nq) - P(:,Nq-1) ) ./ ( Nq*P(:,Nq) );
    end
    w = 2 ./ ( (Nq-1)*Nq*P(:,Nq).^2 );
end

function x = resoudre_thomas(b, a, c, d)
    n = length(d);
    for i = 2:n
        w = a(i-1) / b(i-1); 
        b(i) = b(i) - w * c(i-1);
        d(i) = d(i) - w * d(i-1);
    end
    x = zeros(n, 1);
    x(n) = d(n) / b(n);
    for i = n-1:-1:1
        x(i) = (d(i) - c(i) * x(i+1)) / b(i);
    end
end