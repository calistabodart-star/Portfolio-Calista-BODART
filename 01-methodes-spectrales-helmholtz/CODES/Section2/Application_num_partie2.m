% Résolution de l'équation différentielle -u'' + alpha*u = f sur l'intervalle [-1, 1] avec les conditions aux limites de Dirichlet u(-1)=u(1)=0
clear; clc; close all; % Efface les variables de l'espace de travail, vide la console et ferme toutes les fenêtres graphiques ouvertes.

% -------------------------------------------------------------------------
% Paramètres et Fonctions de base

alpha = 1; % Définit la constante alpha utilisée dans (*)

% Solution exacte
u_exact = @(x) sin(3*pi*x) .* (x.^3 - 1); % Fonction pour la solution analytique exacte u(x) = sin(πx), qui respecte bien u(-1)=u(1)=0

u_prime_exact = @(x) 3*pi*cos(3*pi*x).*(x.^3 - 1) + 3*x.^2.*sin(3*pi*x); % Dérivée première u' (pour l'erreur en norme H1)

u_second_exact = @(x) -9*pi^2*sin(3*pi*x).*(x.^3 - 1) + 18*pi*x.^2.*cos(3*pi*x) + 6*x.*sin(3*pi*x); % Dérivée seconde u''

% Second membre f(x) calculé analytiquement
f = @(x) -u_second_exact(x) + alpha .* u_exact(x); 

% Grille de référence pour le calcul de l'erreur
x_fine = linspace(-1, 1, 1000)'; % Crée un vecteur colonne de 1000 points uniformément répartis entre -1 et 1 pour une évaluer la solution
u_ex_fine = u_exact(x_fine); % Évalue la solution exacte sur cette grille pour servir de référence dans le calcul des erreurs
up_ex_fine = u_prime_exact(x_fine);

% Initialisation des variables pour stocker les résultats des courbes 

N_spec_vals = 4:2:50;  % Crée un vecteur [4, 6, 8, ..., 50] définissant les différentes valeurs de N (degré maximal) pour la méthode spectrale
% Alloue des tableaux remplis de zéros de la même taille que N_spec_vals 
err_spec_Linf = zeros(size(N_spec_vals)); %stockera les erreurs en norme infinie
err_spec_H1   = zeros(size(N_spec_vals)); %stockera les erreurs en norme H1
time_spec     = zeros(size(N_spec_vals)); %stockera le temps d'execution
cond_spec     = zeros(size(N_spec_vals)); %stockera le conditionnement



N_df_vals = 10:10:300; % Crée un vecteur [10, 20, 30, ..., 300] définissant le nombre de sous-intervalles pour les différences ginies et les éléments finis
% Alloue un tableau rempli de zéros de la même taille que N_df_vals 
err_df = zeros(size(N_df_vals)); %stockera les erreurs en norme infinie
err_df_H1   = zeros(size(N_df_vals)); %stockera les erreurs en norme H1
time_df     = zeros(size(N_df_vals)); %stockera le temps d'execution
cond_df     = zeros(size(N_df_vals)); %stockera le conditionnement




% -------------------------------------------------------------------------
% Méthode de Galerkin avec polynômes de Legendre (Spectrale)

disp('Début des calculs spectraux...');
num_runs_spec = 100;

for idx = 1:length(N_spec_vals) % Boucle sur chaque valeur de N pour la méthode spectrale
    N = N_spec_vals(idx); % Extrait la valeur actuelle de N (ordre de troncature de la base de Legendre)
    size_mat = N - 1; % Définit la taille du système linéaire : (N-1) car les indices vont de k=0 à N-2
    
    tic; %démarre le timer
    for run = 1:num_runs_spec
        S = zeros(size_mat, size_mat); % Initialise la matrice de rigidité S avec des zéros
        M = zeros(size_mat, size_mat); % Initialise la matrice de masse M avec des zéros
        F = zeros(size_mat, 1); % Initialise le vecteur colonne du second membre F avec des zéros
    
        N_quad = N + 2; % N+2 points pour garantir une bonne précision
        [xq, wq] = gauss_lobatto(N_quad);
        f_q = f(xq); % Pré-évaluation de f(x) sur les points de quadrature
    
        for k = 0:N-2 
            % Matrice de rigidité S (Diagonale)
            S(k+1, k+1) = 4*k + 6; 
        
            % Matrice de masse M (Tridiagonale)
            M(k+1, k+1) = 2/(2*k+1) + 2/(2*k+5); 
            if k+2 <= N-2 
                M(k+1, k+3) = -2/(2*k+5);  
                M(k+3, k+1) = -2/(2*k+5); 
            end
        
            % Calcul du second membre F (Quadrature)
            phi_k_q = legendreP(k, xq) - legendreP(k+2, xq); % Évaluation vectorisée
            F(k+1) = sum(wq .* f_q .* phi_k_q); % Intégration algébrique
        end
    
        % Résolution du système linéaire B*c = F
        B = S + alpha * M; % Assemble la matrice globale du système B en combinant rigidité et masse pondérée par alpha
        c = resoudre_cholesky(B,F); % Résout le système linéaire B*c = F pour trouver le vecteur des coefficients c (les degrés de liberté)
    end
    time_spec(idx) = toc / num_runs_spec; %coupe le timer et stocke le temps moyen
    cond_spec(idx) = cond(B); %prend le conditionnement de B

    % Reconstruction de la solution sur la grille fine
    u_approx_spec = zeros(size(x_fine)); % Initialise le vecteur de la solution approchée spectrale avec des zéros
    up_approx = zeros(size(x_fine));

    for k = 0:N-2 % Boucle sur chaque fonction de base pour assembler la solution globale
        phi_k = legendreP(k, x_fine) - legendreP(k+2, x_fine); % Évalue la k-ième fonction de base phi_k sur la grille fine
        phip_k = -(2*k+3) * legendreP(k+1, x_fine);
        u_approx_spec = u_approx_spec + c(k+1) * phi_k; % Ajoute la contribution de cette fonction de base pondérée par son coefficient c_k
        up_approx = up_approx + c(k+1) * phip_k;
    end
    
    % Calcul de l'erreur L-infini
    err_spec_Linf(idx) = max(abs(u_approx_spec - u_ex_fine)); % Calcule la norme infini (erreur maximale absolue) entre la solution spectrale et la solution exacte, puis la stocke
    err_spec_H1(idx) = sqrt(trapz(x_fine, (u_approx_spec - u_ex_fine).^2) + trapz(x_fine, (up_approx - up_ex_fine).^2)); %Calcule la norme H1 entre la solution spectrale et la solution exacte, puis la stocke
end

% ------------------------------------------------------------------------
% Méthode des différences finies 
disp('Début des calculs différences finies...');
for idx = 1:length(N_df_vals) % Boucle sur les différentes tailles de maillage pour les différences finies
    N_df = N_df_vals(idx); % Extrait le nombre d'intervalles N_df pour l'itération courante
    size_mat = N_df - 1; % Calcule le nombre de points intérieurs (inconnues du système), qui est N_df - 1
    
    h = 2 / N_df; % Calcule le pas spatial h (longueur du domaine divisée par le nombre d'intervalles)
    x_df = linspace(-1, 1, N_df+1)'; % Crée le vecteur colonne des points de la grille spatiale discrète
    x_int = x_df(2:end-1); % Extrait uniquement les points intérieurs (exclut les bords -1 et 1 où u=0 est connu)
    
    num_runs_df = 100; % Nombre de répétitions pour moyenner le temps

    tic; %démarre le timer pour df
    for iter = 1:num_runs_df
    % Construction de la matrice A_df pour le schéma centré d'ordre 2
        main_diag = (2/h^2 + alpha) * ones(size_mat, 1); % Crée un vecteur pour la diagonale principale : approximation de -u'' (2/h^2) + terme alpha*u
        off_diag = (-1/h^2) * ones(size_mat-1, 1); % Crée un vecteur pour les sur/sous-diagonales : approximation de -u'' (-1/h^2)
        A_df = diag(main_diag) + diag(off_diag, 1) + diag(off_diag, -1); % Assemble la matrice tridiagonale A_df avec la fonction diag
    
        % Second membre
        b_df = f(x_int); % Évalue la fonction source f(x) directement sur les points intérieurs pour former le vecteur b
    
        % Résolution
        u_int = resoudre_thomas(A_df,b_df); % Résout le système linéaire A_df * u_int = b_df pour obtenir la solution aux points intérieurs
    end

    time_df(idx) = toc/num_runs_df; % Arrête le timer et stocke le temps
    cond_df(idx) = cond(A_df); %Prend le conditionemment de A_df

    % Erreur 
    u_ex_int = u_exact(x_int); % Évalue la solution exacte aux points intérieurs pour la comparaison
    err_df(idx) = max(abs(u_int - u_ex_int)); % Calcule l'erreur maximale absolue (norme infini) sur les nœuds de la grille et la stocke
end


disp('Calculs terminés. Génération des figures...');
% -------------------------------------------------------------------------
% Affichage des résultats

figure('Position', [100, 100, 800, 600]); % Crée une nouvelle fenêtre graphique vide.

% Droite de référence pente -2 pour la comparaison
ref_N = N_df_vals - 1; % On s'aligne sur la taille réelle du système (N-1)
C_ref = err_df(1) * ref_N(1)^2; 
ref_pente_2 = C_ref ./ (ref_N.^2);

loglog(N_df_vals-1, err_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
hold on; 
loglog(N_spec_vals-1, err_spec_Linf, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(N_spec_vals-1, err_spec_H1, '--dr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');
loglog(ref_N, ref_pente_2, ':k', 'LineWidth', 2); % Droite de pente -2 affichée correctement

grid on; % Active la grille sur le graphique pour faciliter la lecture.
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes
xlabel('Taille du système linéaire (Nombre de variables)'); % Ajoute une étiquette à l'axe des abscisses (x).
ylabel('Erreur'); % Ajoute une étiquette à l'axe des ordonnées (y), précisant la norme utilisée.
title('Convergence : Spectrale vs Différences Finies'); % Définit le titre principal du graphique.
lgd=legend('DF - Norme L^\infty', ...
       'Spectrale - Norme L^\infty', 'Spectrale - Norme H^1', ...
       'Pente de référence O(N^{-2})', 'Location', 'southwest'); % Ajoute une légende en bas à gauche pour identifier chaque courbe.
fontsize(lgd,15,'points');


% -------------------------------------------------------------------------

disp('--- Taux de convergence moyens calculés ---');

% Différences finies : on utilise tous les points
p_df_linf = polyfit(log(N_df_vals), log(err_df), 1);
fprintf('Différences Finies (L-inf) : Ordre %.2f\n', -p_df_linf(1));

% Spectrale : on filtre les points avant le plateau
% Le seuil pour H1 est un peu plus haut car la dérivée amplifie le bruit machine
valid_idx_linf = err_spec_Linf > 1e-13;
valid_idx_h1   = err_spec_H1 > 1e-11; 

if sum(valid_idx_linf) > 1
    p_spec_linf = polyfit(log(N_spec_vals(valid_idx_linf)), log(err_spec_Linf(valid_idx_linf)), 1);
    fprintf('Spectrale (L-inf, partie valide) : Ordre exponentiel (Pente apparente : %.2f)\n', -p_spec_linf(1));
end

if sum(valid_idx_h1) > 1
    p_spec_h1 = polyfit(log(N_spec_vals(valid_idx_h1)), log(err_spec_H1(valid_idx_h1)), 1);
    fprintf('Spectrale (H1, partie valide)    : Ordre exponentiel (Pente apparente : %.2f)\n', -p_spec_h1(1));
end

disp(' ');
disp('Note: Pour la méthode spectrale, l''erreur décroît en O(e^{-cN}).');
disp('Le taux (la pente en log-log) augmente donc continuellement avec N,');
disp('jusqu''à atteindre la limite de précision de la machine.');

% -------------------------------------------------------------------------
figure('Position', [100, 100, 1000, 400]);

% Temps de calcul
subplot(1, 2, 1);
plot(N_df_vals-1, time_df, '-ob', 'LineWidth', 1.5); hold on;
plot(N_spec_vals-1, time_spec, '-sr', 'LineWidth', 1.5);
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes
yscale log;
xlabel('Degrés de liberté (Taille du système N)'); ylabel('Temps (secondes)');
title('Temps de calcul CPU');
lgd=legend('Différences Finies', 'Spectrale', 'Location', 'northwest');
fontsize(lgd,15,'points');
% -------------------------------------------------------------------------

% Conditionnement
subplot(1, 2, 2);
loglog(N_df_vals-1, cond_df, '-ob', 'LineWidth', 1.5); hold on;
loglog(N_spec_vals-1, cond_spec, '-sr', 'LineWidth', 1.5);
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes
xlabel('Degrés de liberté (Taille du système N)'); ylabel('\kappa(A)');
title('Conditionnement des matrices');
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
ax.FontSize=20; %Changer la taille du texte des axes
xlabel('Taille de la matrice (Degrés de liberté)');
ylabel('Taux de convergence local (Ordre p)');
title('Évolution du taux de convergence en fonction de la taille du système');
lgd=legend('Différences Finies', 'Spectrale (Galerkin-Legendre)', 'Location', 'northwest');
fontsize(lgd,15,'points');

ylim([0, max_y_axis + 2]);

% -------------------------------------------------------------------------
% Graphique d'efficacité : Erreur en fonction du Temps CPU (1D)

figure('Name', 'Efficacite : Erreur vs Temps CPU', 'Position', [150, 150, 700, 550]);

% Courbe des Différences Finies (Norme L-infini)
% On trace le temps CPU en abscisse (x) et l'erreur en ordonnée (y)
loglog(time_df, err_df, '-ob', 'LineWidth', 1.5, 'MarkerFaceColor', 'b');
hold on;

% Courbe de la Méthode Spectrale (Norme L-infini)
loglog(time_spec, err_spec_Linf, '-sr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Courbe de la Méthode Spectrale (Norme H1)
loglog(time_spec, err_spec_H1, '--dr', 'LineWidth', 1.5, 'MarkerFaceColor', 'r');

% Configuration de la grille et des axes
grid on;
ax = gca; %accéder à l'objet courant Axes
ax.FontSize=20; %Changer la taille du texte des axes
ax.GridLineStyle = ':';
ax.XMinorGrid = 'on';
ax.YMinorGrid = 'on';

% Étiquettes et titre
xlabel('Temps de calcul CPU (secondes)');
ylabel('Erreur d''approximation');
title('Profil d''efficacité : Erreur en fonction du Temps CPU 1D');

% Légende
lgd=legend('Différences Finies (L^\infty)', ...
       'Spectrale (L^\infty)', ...
       'Spectrale (H^1)', ...
       'Location', 'southwest');
fontsize(lgd,15,'points');

hold off;







% -------------------------------------------------------------------------
% Fonction auxiliaire

% Fonction locale pour évaluer les polynômes de Legendre de degré n en des points x
function L = legendreP(n, x)
    if n == 0, L = ones(size(x)); return; end % Cas de base : P_0(x) = 1. Renvoie un tableau de 1 de la même taille que x
    if n == 1, L = x; return; end % Cas de base : P_1(x) = x. Renvoie le tableau x directement
    L0 = ones(size(x)); L1 = x; % Initialise les deux premiers polynômes (P_0 et P_1) pour la récurrence
    for i = 1:n-1 % Boucle pour calculer itérativement le polynôme jusqu'au degré n
        L = ((2*i+1)*x.*L1 - i*L0)/(i+1); % Applique la relation de récurrence de Bonnet pour générer P_{i+1}(x)
        L0 = L1; L1 = L; % Met à jour les termes L0 et L1 pour la prochaine itération de la boucle
    end
end


function x = resoudre_thomas(A, d)
    % Résolution d'un système tridiagonal A*x = d par l'algorithme de Thomas
    n = length(d);
    
    % Extraction des diagonales
    b = diag(A);       % Diagonale principale
    a = diag(A, -1);   % Sous-diagonale
    c = diag(A, 1);    % Sur-diagonale
    
    % Phase de descente 
    for i = 2:n
        w = a(i-1) / b(i-1); % Multiplicateur
        b(i) = b(i) - w * c(i-1);
        d(i) = d(i) - w * d(i-1);
    end
    
    % Phase de remontée
    x = zeros(n, 1);
    x(n) = d(n) / b(n);
    for i = n-1:-1:1
        x(i) = (d(i) - c(i) * x(i+1)) / b(i);
    end
end

function x = resoudre_cholesky(A, b)
    % Résolution de A*x = b par factorisation de Cholesky (pour matrice symétrique définie positive)
    n = length(b);
    L = zeros(n, n);
    
    % Factorisation de Cholesky : A = L * L'
    for j = 1:n
        somme_diag = 0;
        for k = 1:j-1
            somme_diag = somme_diag + L(j, k)^2;
        end
        L(j, j) = sqrt(A(j, j) - somme_diag);
        
        for i = j+1:n
            somme_ext = 0;
            for k = 1:j-1
                somme_ext = somme_ext + L(i, k) * L(j, k);
            end
            L(i, j) = (A(i, j) - somme_ext) / L(j, j);
        end
    end
    
    % Résolution de L * y = b (Descente)
    y = zeros(n, 1);
    for i = 1:n
        somme = L(i, 1:i-1) * y(1:i-1);
        y(i) = (b(i) - somme) / L(i, i);
    end
    
    % Résolution de L' * x = y (Remontée)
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