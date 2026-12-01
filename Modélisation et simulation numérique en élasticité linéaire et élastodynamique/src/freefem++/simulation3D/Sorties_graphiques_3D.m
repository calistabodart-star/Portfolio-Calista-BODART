% Nettoyage de l'espace de travail
clear all; close all; clc;

% Chargement des données générées par FreeFEM++ en 3D
% Vérifier que les fichiers .dat sont dans le même dossier que ce script
data_pin = load('deplacementsP_pin_3D.dat');
data_charme = load('deplacementsP_charme_3D.dat');

% Extraction des colonnes pour le Pin Sylvestre
e_pin = data_pin(:, 1);          % Épaisseur e (m)
descente_pin = data_pin(:, 2);   % Déplacement (m)

% Extraction des colonnes pour le Charme Commun
e_charme = data_charme(:, 1);        % Épaisseur e (m)
descente_charme = data_charme(:, 2); % Déplacement (m)

% Création et paramétrage du graphique unique
figure('Name', 'Comparaison Déplacements 3D - Pin vs Charme', 'Color', 'w', 'Position', [100, 100, 800, 600]);
hold on;

% Tracé pour le Pin Sylvestre (en bleu)
plot(e_pin, descente_pin, '-b', 'LineWidth', 2, 'DisplayName', 'Pin Sylvestre');
plot(e_pin, descente_pin, 'ob', 'MarkerSize', 5, 'MarkerFaceColor', 'b', 'HandleVisibility', 'off'); 

% Tracé pour le Charme Commun (en rouge)
plot(e_charme, descente_charme, '-r', 'LineWidth', 2, 'DisplayName', 'Charme Commun');
plot(e_charme, descente_charme, 'or', 'MarkerSize', 5, 'MarkerFaceColor', 'r', 'HandleVisibility', 'off'); 

% Ajout des labels et du titre
xlabel('Epaisseur de la poutre e (m)', 'FontSize', 18, 'FontWeight', 'bold');
ylabel('Descente du point P (m)', 'FontSize', 18, 'FontWeight', 'bold');
title('Comparaison de la flèche maximale en 3D selon l''essence du bois', 'FontSize', 20);

% Ajout de la légende et de la grille
legend('Location', 'northeast', 'FontSize', 16);
grid on;
set(gca, 'FontSize', 16);