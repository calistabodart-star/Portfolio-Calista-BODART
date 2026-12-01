% Définition des paramètres 
L = pi; % Longueur de la corde en mètres
c = 12; % Vitesse de propagation de l'onde en m/s
T = 0.5; % Temps final de la simulation en secondes 

% Paramètres de discrétisation spatiale
Nx = 200; % Nombre de noeuds spatiaux intérieurs
h = L / (Nx + 1); % Pas d'espace entre deux noeuds
x = linspace(0, L, Nx + 2)'; % Vecteur colonne des coordonnées spatiales (bords inclus)
x_int = x(2:end-1); % Extraction des noeuds intérieurs (conditions de Dirichlet aux bords)

% Assemblage de la matrice de masse M pour les éléments finis P1
e = ones(Nx, 1); % Vecteur colonne de 1 pour les diagonales
% Création de la matrice tridiagonale M (taille Nx par Nx)
M = (h / 6) * spdiags([e, 4*e, e], [-1, 0, 1], Nx, Nx); 

% Assemblage de la matrice de rigidité R pour les éléments finis P1
% Création de la matrice tridiagonale R (taille Nx par Nx)
R = (c^2 / h) * spdiags([-e, 2*e, -e], [-1, 0, 1], Nx, Nx); 

% Paramètres de discrétisation temporelle
% Choix du pas de temps dt pour assurer la stabilité du schéma explicite
dt = 0.5 * h / c; % Condition CFL
Nt = ceil(T / dt); % Nombre total de pas de temps
dt = T / Nt; % Réajustement de dt pour tomber exactement sur le temps final T
valeurs_t = linspace(0, T, Nt); % Vecteur temps pour l'axe des abscisses

% -------------------------------------------------------------------------
% Pré-calcul de l'inverse de M multiplié par R pour optimiser la boucle temporelle
% Résoudre M \ R est plus efficace que d'inverser M à chaque itération
MinvR = M \ R; 

instruments = {'Violon', 'Guitare', 'Piano'}; % Liste des instruments à simuler

t_instants = [0, 0.05, 0.1, 0.15, 0.2]; % Instants précis pour la chronophotographie (en secondes)

% Boucle sur les trois instruments pour générer les calculs et les vidéos
for instr_idx = 1:3
    nom_instrument = instruments{instr_idx}; % Récupération du nom de l'instrument
    
    % Définition de la condition initiale u0(x) selon l'instrument
    switch nom_instrument
        case 'Violon'
            % Condition initiale pour le violon : 0.03*x*(pi-x)
            u0 = 0.03 * x_int .* (pi - x_int);
        case 'Guitare'
            % Condition initiale pour la guitare : pi/2 - |x - pi/2|
            u0 = pi/2 - abs(x_int - pi/2);
        case 'Piano'
            % Condition initiale pour le piano : indicatrice sur [1/4, 3/4]
            % On utilise un tableau logique converti en double
            u0 = double(x_int >= 1/4 & x_int <= 3/4);
    end
    
    % Initialisation des vecteurs d'état
    zeta = u0; % Déplacement initial aux noeuds intérieurs (vecteur zeta_0)
    xi = zeros(Nx, 1); % Vitesse initiale v0(x) = 0 (vecteur xi_0)

    % Initialisation des tableaux de stockage pour les graphiques
    valeurs_U = zeros(Nx + 2, Nt);  % Stockage de tous les déplacements spatio-temporels
    valeurs_Ec = zeros(1, Nt);      % Stockage de l'énergie cinétique
    valeurs_Ep = zeros(1, Nt);      % Stockage de l'énergie potentielle
    valeurs_Etot = zeros(1, Nt);    % Stockage de l'énergie totale
    
    % Configuration de la figure pour l'animation
    fig = figure('Name', ['Simulation - ', nom_instrument], 'Position', [100, 100, 800, 600]);
    
    % Initialisation de l'objet VideoWriter pour créer le fichier vidéo
    video_filename = ['Animation_', nom_instrument, '.avi']; % Nom du fichier vidéo
    v = VideoWriter(video_filename); % Création de la vidéo
    v.FrameRate = 30; % Définition du nombre d'images par seconde
    open(v); % Ouverture du flux vidéo pour l'écriture
    
    % Boucle d'intégration temporelle (Schéma de Runge-Kutta Nyström ordre 2)
    for n = 1:Nt
        % Sauvegarde du déplacement total (incluant les bords à 0)
        u_total = [0; zeta; 0]; 
        valeurs_U(:, n) = u_total;
        
        % Calcul des énergies à l'instant n
        Ec = 0.5 * xi' * M * xi;       % Énergie cinétique 1/2 * M * v^2
        Ep = 0.5 * zeta' * R * zeta;   % Énergie potentielle 1/2 * R * u^2
        valeurs_Ec(n) = Ec;
        valeurs_Ep(n) = Ep;
        valeurs_Etot(n) = Ec + Ep;     % L'énergie totale doit être conservée

        % Calcul de f(t_n, zeta_n, xi_n) pour l'étape k1
        % L'équation est z'' = - M^-1 * R * z, donc f = - MinvR * (zeta + dt/2 * xi)
        k1 = - MinvR * (zeta + (dt / 2) * xi); 
        zeta_next = zeta + dt * xi + (dt^2 / 2) * k1; % Mise à jour du déplacement (zeta_{n+1}) au nouveau pas de temps
        xi_next = xi + dt * k1; % Mise à jour de la vitesse (xi_{n+1}) au nouveau pas de temps
        
        % Remplacement des anciens vecteurs par les nouveaux
        zeta = zeta_next; 
        xi = xi_next;
        
        % Visualisation tous les 5 pas de temps pour ne pas ralentir excessivement le code
        if mod(n, 5) == 0
            u_total = [0; zeta; 0]; % Reconstruction du déplacement total (ajout des bords u=0 à gauche et à droite)
            plot(x, u_total, 'b-', 'LineWidth', 2);  % Tracé de la position de la corde
            axis([0 L -2 2]); % Fixation des limites des axes pour garder un cadre de vue constant
            grid on; % Ajout d'une grille pour faciliter la lecture
            title(sprintf('Corde vibrante (%s) - Temps : %.3f s', nom_instrument, n*dt));% Ajout du titre dynamique affichant le temps courant
            xlabel('Position x (m)'); % Label de l'axe des abscisses
            ylabel('Déplacement u(t,x)'); % Label de l'axe des ordonnées
            drawnow; % Rafraîchissement forcé de la figure
            frame = getframe(fig); % Capture de l'image courante de la figure
            writeVideo(v, frame);  % Ajout de l'image capturée dans le fichier vidéo
        end
    end
    
   
    close(v); % Fermeture du flux vidéo
    
    close(fig); % Fermeture de la figure pour passer proprement à la suivante





% Création des graphiques
    fig = figure('Name', ['Résultats - ', nom_instrument], 'Position', [100, 100, 1200, 800]);
    
    % Graphique 1 : Chronophotographie 
    subplot(2, 2, 1);
    hold on;
    colors = lines(length(t_instants)); % Palette de couleurs
    for i = 1:length(t_instants)
        % Trouver l'indice temporel le plus proche de l'instant souhaité
        [~, idx] = min(abs(valeurs_t - t_instants(i)));
        plot(x, valeurs_U(:, idx), 'Color', colors(i,:), 'LineWidth', 2, ...
             'DisplayName', sprintf('t = %.2f s', t_instants(i)));
    end
    title(sprintf('Chronophotographie (%s)', nom_instrument));
    xlabel('Position x (m)'); ylabel('Déplacement u(t,x)');
    legend('Location', 'best');
    grid on;

% ------------------------------------------------------------  

    % Graphique 2 : Conservation de l'énergie 
    subplot(2, 2, 2);
    plot(valeurs_t, valeurs_Ec, 'b-', 'LineWidth', 1.5, 'DisplayName', 'Énergie Cinétique (Ec)');
    hold on;
    plot(valeurs_t, valeurs_Ep, 'r-', 'LineWidth', 1.5, 'DisplayName', 'Énergie Potentielle (Ep)');
    plot(valeurs_t, valeurs_Etot, 'k--', 'LineWidth', 2, 'DisplayName', 'Énergie Totale (Etot)');
    title(sprintf('Évolution des énergies (%s)', nom_instrument));
    xlabel('Temps t (s)'); ylabel('Énergie (Joules)');
    legend('Location', 'best');
    grid on;

% ------------------------------------------------------------  

    % Graphique 3 : Surface Spatio-temporelle 3D 
    subplot(2, 2, [3, 4]); % Prend toute la largeur en bas
    % Création des grilles pour la surface 3D
    [T_grid, X_grid] = meshgrid(valeurs_t, x);
    % Tracé de la surface
    surf(T_grid, X_grid, valeurs_U, 'EdgeColor', 'none');
    view(-30, 45); % Angle de vue isométrique
    colormap('jet');
    colorbar; % Barre d'échelle des couleurs
    title(sprintf('Surface spatio-temporelle de la vibration (%s)', nom_instrument));
    xlabel('Temps t (s)'); ylabel('Position x (m)'); zlabel('Déplacement u(t,x)');
    
end

disp('Simulations terminées et vidéos enregistrées avec succès.'); % Affichage d'un message dans la console indiquant la fin du traitement
