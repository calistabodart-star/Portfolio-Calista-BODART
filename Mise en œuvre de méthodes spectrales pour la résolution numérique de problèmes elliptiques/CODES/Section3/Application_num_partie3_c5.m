% Résolution de l'équation différentielle -\Delta u + alpha*u = f sur [-1, 1]x[-1, 1] 
% avec conditions aux limites de Dirichlet u=0 sur les bords.
clear; clc; close all;

% -------------------------------------------------------------------------
% Paramètres et Fonctions de base

alpha = 1; 

% Définition des composantes 1D (X et Y) de la solution exacte
X  =  @(x) (x.^2 - 1) .* x.^6 .* log(x.^2 + (x==0));
Y  =  @(y) (y.^2 - 1) .* y.^6 .* log(y.^2 + (y==0));

% Dérivées premières analytiques de X(x) et Y(y)
X_prime = @(x) (8*x.^7 - 6*x.^5) .* log(x.^2 + (x==0)) + 2*x.^7 - 2*x.^5;
Y_prime = @(y) (8*y.^7 - 6*y.^5) .* log(y.^2 + (y==0)) + 2*y.^7 - 2*y.^5;

% Dérivées secondes analytiques pour le Laplacien
X_second =  @(x) (56*x.^6 - 30*x.^4) .* log(x.^2 + (x==0)) + 30*x.^6 - 22*x.^4;
Y_second =  @(y) (56*y.^6 - 30*y.^4) .* log(y.^2 + (y==0)) + 30*y.^6 - 22*y.^4;

% Solution exacte 2D complète
u_exact = @(x, y) X(x) .* Y(y); 

% Second membre exact f = -\Delta u + alpha*u
% Sachant que \Delta u = X''(x)Y(y) + X(x)Y''(y)
f_exact = @(x, y) -(X_second(x).*Y(y) + X(x).*Y_second(y)) + alpha * u_exact(x, y);

% Grille de référence fine 2D pour le calcul de l'erreur
x_fine = linspace(-1, 1, 100)'; 
y_fine = linspace(-1, 1, 100)';
[X_fine, Y_fine] = meshgrid(x_fine, y_fine);
u_ex_fine = u_exact(X_fine, Y_fine);

% Dérivées partielles exactes 2D
u_ex_dx_fine = X_prime(X_fine) .* Y(Y_fine);
u_ex_dy_fine = X(X_fine) .* Y_prime(Y_fine);

% Paramètres des boucles
N_spec_vals = 4:2:70; % On s'arrête à 70 car la taille devient (69^2) = 47661 (Matrice 47661 x 47661)
err_spec_Linf = zeros(size(N_spec_vals));
err_spec_H1   = zeros(size(N_spec_vals)); 
time_spec     = zeros(size(N_spec_vals)); 
cond_spec     = zeros(size(N_spec_vals)); 

N_df_vals = 10:10:250; % On s'arrête à 200 (Matrice 396601 x 39601)
err_df = zeros(size(N_df_vals)); 
time_df     = zeros(size(N_df_vals)); 
cond_df     = zeros(size(N_df_vals)); 

% -------------------------------------------------------------------------
% Méthode de Galerkin 2D (Spectrale)

disp('Début des calculs spectraux...');
num_runs_spec = 10; % On moyenne sur 10 runs pour éviter que ce soit trop long

for idx = 1:length(N_spec_vals)
    N = N_spec_vals(idx);
    size_1d = N - 1; 
    size_2d = size_1d^2; 
    
    tic; % Début du chronomètre pour la méthode spectrale
    for run = 1:num_runs_spec
        % Assemblage des matrices 1D exactes
        S_1D = zeros(size_1d, size_1d);
        M_1D = zeros(size_1d, size_1d);
        for k = 0:N-2 
            S_1D(k+1, k+1) = 4*k + 6; 
            M_1D(k+1, k+1) = 2/(2*k+1) + 2/(2*k+5);
            if k+2 <= N-2 
                M_1D(k+1, k+3) = -2/(2*k+5); 
                M_1D(k+3, k+1) = -2/(2*k+5);
            end
        end

        % Tensorisation 2D
        K_Laplacien = kron(M_1D, S_1D) + kron(S_1D, M_1D);
        K_Masse = kron(M_1D, M_1D);
        B = K_Laplacien + alpha * K_Masse; 

        % Calcul du second membre 2D (F)
        % On choisit N_quad = N + 2 pour garantir une intégration précise
        N_quad = N + 2; 
        [xq, wq] = gauss_lobatto(N_quad);
        
        % Pré-évaluation des fonctions analytiques sur les points de quadrature
        X_q = X(xq); X_sec_q = X_second(xq);
        Y_q = Y(xq); Y_sec_q = Y_second(xq);

        % Calcul du second membre 2D (F)
        F = zeros(size_1d, size_1d);
        for k = 0:N-2
            % Évaluation vectorisée des fonctions de base aux points de quadrature
            phi_k_q = legendreP(k, xq) - legendreP(k+2, xq);
            
            % Intégration par produit scalaire (Quadrature)
            val_X     = sum(wq .* X_q .* phi_k_q);
            val_X_sec = sum(wq .* X_sec_q .* phi_k_q);

            for l = 0:N-2
                phi_l_q = legendreP(l, xq) - legendreP(l+2, xq);
                
                % Intégration par produit scalaire (Quadrature)
                val_Y     = sum(wq .* Y_q .* phi_l_q);
                val_Y_sec = sum(wq .* Y_sec_q .* phi_l_q);

                % Assemblage
                F(k+1, l+1) = -(val_X_sec * val_Y + val_X * val_Y_sec) + alpha * (val_X * val_Y);
            end
        end
        F_vec = reshape(F, [size_2d, 1]); 

        % Résolution du système linéaire
        c_vec = resoudre_gradient_conjugue(B, F_vec, 1e-13, 1000);
    end
    time_spec(idx) = toc / num_runs_spec; % Temps moyen d'exécution
    
    cond_spec(idx) = cond(B);

    % Reconstruction 2D (Hors de la boucle de temps)
    c_mat = reshape(c_vec, [size_1d, size_1d]);
    u_approx_spec = zeros(size(X_fine));
    up_x_approx   = zeros(size(X_fine));
    up_y_approx   = zeros(size(X_fine));
    for k = 0:N-2
        phi_k_x  = legendreP(k, X_fine) - legendreP(k+2, X_fine);
        phip_k_x = -(2*k+3) * legendreP(k+1, X_fine);
        for l = 0:N-2
            phi_l_y  = legendreP(l, Y_fine) - legendreP(l+2, Y_fine);
            phip_l_y = -(2*l+3) * legendreP(l+1, Y_fine);
            
            u_approx_spec = u_approx_spec + c_mat(k+1, l+1) * (phi_k_x .* phi_l_y);
            up_x_approx   = up_x_approx   + c_mat(k+1, l+1) * (phip_k_x .* phi_l_y);
            up_y_approx   = up_y_approx   + c_mat(k+1, l+1) * (phi_k_x .* phip_l_y);
        end
    end
    
    % Calcul des erreurs (Hors de la boucle de temps)
    err_spec_Linf(idx) = max(abs(u_approx_spec(:) - u_ex_fine(:)));
    err_L2_sq = (u_approx_spec - u_ex_fine).^2;
    err_dx_sq = (up_x_approx - u_ex_dx_fine).^2;
    err_dy_sq = (up_y_approx - u_ex_dy_fine).^2;
    int_L2 = trapz(y_fine, trapz(x_fine, err_L2_sq, 2));
    int_dx = trapz(y_fine, trapz(x_fine, err_dx_sq, 2));
    int_dy = trapz(y_fine, trapz(x_fine, err_dy_sq, 2));
    err_spec_H1(idx) = sqrt(int_L2 + int_dx + int_dy);
end

% ------------------------------------------------------------------------
% Méthode des différences finies 2D

disp('Début des calculs différences finies...');
num_runs_df = 100; % On moyenne sur 100 runs car c'est très rapide

for idx = 1:length(N_df_vals)
    N_df = N_df_vals(idx);
    size_1d = N_df - 1;
    size_2d = size_1d^2; 
    
    h = 2 / N_df; 
    x_df = linspace(-1, 1, N_df+1)'; 
    x_int = x_df(2:end-1); 
    [X_int, Y_int] = meshgrid(x_int, x_int); 
    
    tic; % Début du chronomètre pour les différences finies
    for run = 1:num_runs_df
        % Construction de la matrice 1D au format creux
        e = ones(size_1d, 1);
        T_1D = spdiags([-e, 2*e, -e], [-1, 0, 1], size_1d, size_1d) / h^2;
        I_1D = speye(size_1d); 
        
        % Matrice 2D globale
        A_df = kron(I_1D, T_1D) + kron(T_1D, I_1D) + alpha * speye(size_2d);
        
        % Second membre
        b_df = f_exact(X_int, Y_int);
        b_vec = b_df(:); 
        
        % Résolution par Gradient Conjugué 
        u_int_vec = resoudre_gradient_conjugue(A_df, b_vec, 1e-10, 2000); 
    end
    time_df(idx) = toc / num_runs_df; % Temps moyen d'exécution
    
    cond_df(idx) = condest(A_df); 

    % Calcul de l'erreur (Hors de la boucle de temps)
    u_int_mat = reshape(u_int_vec, [size_1d, size_1d]);
    u_ex_int = u_exact(X_int, Y_int);
    err_df(idx) = max(abs(u_int_mat(:) - u_ex_int(:)));
end

disp('Calculs terminés. Génération des figures...');

% -------------------------------------------------------------------------
% Affichage des résultats

% Convergence
figure('Position', [100, 100, 850, 650]); % Crée une fenêtre

% Calcul des degrés de liberté (Nombre total de variables dans le système)
% En 2D, la taille totale de la matrice est (N-1)^2
DOF_df   = (N_df_vals - 1).^2;   
DOF_spec = (N_spec_vals - 1).^2;

% Calcul de la droite de référence pour les différences finies
% En 1D, le schéma est d'ordre 2 par rapport à N (O(N^-2))
% En 2D, comme le nombre total de variables est N_DOF = N^2, le pas d'espace h vaut environ 1/sqrt(N_DOF)
% Le schéma étant d'ordre 2 en h (O(h^2)), l'erreur se comporte donc en O(1/N_DOF)
C_ref = err_df(1) * DOF_df(1); % Constante d'alignement sur le premier point des DF
ref_pente_2D = C_ref ./ DOF_df;

% Tracé des courbes
% Courbe des Différences Finies (Norme L-infini)
loglog(DOF_df, err_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
hold on; 

% Courbe Spectrale (Norme L-infini)
loglog(DOF_spec, err_spec_Linf, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Courbe Spectrale (Norme H1) - En pointillés rouges avec marqueurs triangles 
loglog(DOF_spec, err_spec_H1, '--dr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Droite de référence O(1/N_DOF)
loglog(DOF_df, ref_pente_2D, ':k', 'LineWidth', 2); 

% Mise en forme du graphique
grid on; % Active la grille principale
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes 
ax.GridLineStyle = ':'; % Grille en pointillés fins 
ax.XMinorGrid = 'on';  % Grille secondaire pour l'échelle log
ax.YMinorGrid = 'on';

% Étiquettes des axes et titre
xlabel('Taille du système linéaire (Nombre de variables total en 2D)'); 
ylabel('Erreur'); 
title('Convergence 2D : Spectrale vs Différences Finies'); 

% Légende placée en bas à gauche pour ne pas masquer les courbes
lgd=legend('DF - Norme L^\infty', ...
       'Spectrale - Norme L^\infty', ...
       'Spectrale - Norme H^1', ...
       'Pente de référence O(1/N_{DOF})', ...
       'Location', 'southwest');
fontsize(lgd,15,'points');
hold off;


% Temps et Conditionnement
figure('Name', 'Temps de calcul CPU 2D', 'Position', [100, 100, 650, 500]);

% On utilise les degrés de liberté en abscisse
DOF_df   = (N_df_vals - 1).^2;   
DOF_spec = (N_spec_vals - 1).^2;

% Tracé des courbes avec marqueurs pleins 
subplot(1, 2, 1);
plot(DOF_df, time_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); 
hold on;
plot(DOF_spec, time_spec, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Configuration de la grille et des axes
grid on;
yscale log;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=18; %Changer la taille du texte des axes
ax.GridLineStyle = ':'; % Pointillés fins pour la grille

% Légendes et titres
xlabel('Degrés de liberté (Nombre de variables total en 2D)'); 
ylabel('Temps de calcul moyen (secondes)');
title('Évolution du temps de calcul CPU en fonction de la taille du système');
lgd=legend('Différences Finies (Moyenné sur 100 itérations)', ...
       'Spectrale (Moyenné sur 10 itérations)', ...
       'Location', 'northwest');
fontsize(lgd,15,'points');

subplot(1, 2, 2);
loglog(DOF_df, cond_df, '-ob', 'LineWidth', 1.5); hold on;
loglog(DOF_spec, cond_spec, '-sr', 'LineWidth', 1.5);
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes
xlabel('Degrés de liberté'); ylabel('\kappa(A)');
title('Conditionnement des matrices 2D');
lgd=legend('Différences Finies', 'Spectrale', 'Location', 'northwest');
fontsize(lgd,15,'points');

% -------------------------------------------------------------------------

% Calcul du taux local pour les Différences Finies
taux_local_df = -diff(log(err_df)) ./ diff(log(N_df_vals - 1));
N_mid_df = (N_df_vals(1:end-1) + N_df_vals(2:end))/2 - 1;

% Calcul du taux local pour la méthode Spectrale
valid_spec = err_spec_Linf > 1e-12; 
N_valid_spec = N_spec_vals(valid_spec) - 1;
err_valid_spec = err_spec_Linf(valid_spec);

figure('Name', 'Taux local', 'Position', [200, 200, 700, 500]);
plot(N_mid_df, taux_local_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b'); hold on;

max_y_axis = max(taux_local_df);

% On trace la courbe Spectrale s'il y a assez de points
if length(err_valid_spec) >= 2 
    taux_local_spec = -diff(log(err_valid_spec)) ./ diff(log(N_valid_spec));
    N_mid_spec = (N_valid_spec(1:end-1) + N_valid_spec(2:end))/2;
    plot(N_mid_spec, taux_local_spec, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
    
    max_y_axis = max(max_y_axis, max(taux_local_spec));
end

% Ligne de référence
yline(2, '--k', 'Ordre théorique DF (=2)', 'LineWidth', 1.5, 'LabelHorizontalAlignment', 'left');

grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des ax
xlabel('Taille de la matrice (Degrés de liberté)');
ylabel('Taux de convergence local (Ordre p)');
title('Évolution du taux de convergence en fonction de la taille du système');
lgd=legend('Différences Finies', 'Spectrale (Galerkin-Legendre)', 'Location', 'northwest');
fontsize(lgd,15,'points');
ylim([0, max_y_axis + 2]);


% -------------------------------------------------------------------------
% Graphique d'efficacité : Erreur en fonction du Temps CPU (2D)

% Graphique d'efficacité : Erreur en fonction du Temps CPU (1D)
figure('Name', 'Efficacite : Erreur vs Temps CPU', 'Position', [150, 150, 700, 550]);

% Courbe des Différences Finies (Norme L-infini)
loglog(time_df, err_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
hold on;

% Courbe de la Méthode Spectrale (Norme L-infini)
loglog(time_spec, err_spec_Linf, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Courbe de la Méthode Spectrale (Norme H1)
loglog(time_spec, err_spec_H1, '--dr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Configuration de la grille et des axes
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des ax
ax.GridLineStyle = ':';
ax.XMinorGrid = 'on';
ax.YMinorGrid = 'on';

% Étiquettes et titre
xlabel('Temps de calcul CPU (secondes)');
ylabel('Erreur d''approximation');
title('Profil d''efficacité : Erreur en fonction du Temps CPU 2D');

% Légende (on la place AVANT les lignes pour qu'elles ne s'y ajoutent pas par erreur)
lgd=legend('Différences Finies (L^\infty)', ...
       'Spectrale (L^\infty)', ...
       'Spectrale (H^1)', ...
       'Erreur cible',...
       'Location', 'southwest');
fontsize(lgd,15,'points');
% Ajout des coupes

% Coupe horizontale pour l'erreur à 10^-4
yline(1e-4, 'k--', 'Erreur cible (10^{-4})', 'LineWidth', 1.2, ...
    'LabelHorizontalAlignment', 'left', 'LabelVerticalAlignment', 'bottom', 'FontSize', 10);



hold off;



% -------------------------------------------------------------------------
% Fonctions auxiliaires

function L = legendreP(n, x)
    if n == 0, L = ones(size(x)); return; end
    if n == 1, L = x; return; end
    L0 = ones(size(x)); L1 = x;
    for i = 1:n-1 
        L = ((2*i+1)*x.*L1 - i*L0)/(i+1); 
        L0 = L1; L1 = L;
    end
end

function x = resoudre_cholesky(A, b)
    % Fonction conservée du code 1D d'origine.
    % Très lente pour des N élevés en 2D à cause des boucles for non vectorisées.
    n = length(b);
    L = zeros(n, n);
    for j = 1:n
        somme_diag = sum(L(j, 1:j-1).^2);
        L(j, j) = sqrt(A(j, j) - somme_diag);
        for i = j+1:n
            somme_ext = L(i, 1:j-1) * L(j, 1:j-1)';
            L(i, j) = (A(i, j) - somme_ext) / L(j, j);
        end
    end
    y = zeros(n, 1);
    for i = 1:n
        somme = L(i, 1:i-1) * y(1:i-1);
        y(i) = (b(i) - somme) / L(i, i);
    end
    x = zeros(n, 1);
    for i = n:-1:1
        somme = L(i+1:n, i)' * x(i+1:n);
        x(i) = (y(i) - somme) / L(i, i);
    end
end


function [x, w] = gauss_lobatto(Nq)
    % Calcule les noeuds (x) et les poids (w) de la quadrature 
    % de Gauss-Lobatto-Legendre sur le domaine [-1, 1]
    
    x = cos(pi * (0:Nq-1) / (Nq-1))'; % Initialisation via Chebyshev-Gauss-Lobatto
    P = zeros(Nq, Nq);
    xold = 2;
    
    % Méthode de Newton pour trouver les racines de la dérivée de Legendre
    while max(abs(x - xold)) > eps
        xold = x;
        P(:,1) = 1;    
        P(:,2) = x;
        for k = 2:Nq-1
            P(:,k+1) = ( (2*k-1)*x.*P(:,k) - (k-1)*P(:,k-1) ) / k;
        end
        x = xold - ( x.*P(:,Nq) - P(:,Nq-1) ) ./ ( Nq*P(:,Nq) );
    end
    
    % Calcul des poids associés
    w = 2 ./ ( (Nq-1)*Nq*P(:,Nq).^2 );
end


function [x, iter] = resoudre_gradient_conjugue(A, b, tol, max_iter)
    % Résolution de A*x = b par la méthode du Gradient Conjugué
    % A doit être Symétrique Définie Positive (SDP).
    %
    % Entrées :
    %   A        : Matrice du système (creuse de préférence)
    %   b        : Second membre (vecteur colonne)
    %   tol      : Tolérance pour le critère d'arrêt 
    %   max_iter : Nombre maximum d'itérations autorisées
    
    n = length(b);
    x = zeros(n, 1);       % Initialisation de la solution (x_0 = 0)
    
    r = b - A * x;         % Résidu initial (r_0 = b - A*x_0)
    p = r;                 % Direction de descente initiale
    rs_old = r' * r;       % Norme au carré du résidu
    
    for iter = 1:max_iter
        Ap = A * p;                % Une seule multiplication matrice-vecteur par itération !
        
        alpha = rs_old / (p' * Ap); % Pas de déplacement
        x = x + alpha * p;         % Mise à jour de la solution
        r = r - alpha * Ap;        % Mise à jour du résidu
        
        rs_new = r' * r;           % Nouvelle norme du résidu
        
        % Critère d'arrêt : si le résidu est suffisamment petit, on a convergé
        if sqrt(rs_new) < tol
            break;
        end
        
        p = r + (rs_new / rs_old) * p; % Mise à jour de la direction
        rs_old = rs_new;
    end
    
    if iter == max_iter
        warning('Le gradient conjugué a atteint le nombre maximum d''itérations sans converger totalement.');
    end
end