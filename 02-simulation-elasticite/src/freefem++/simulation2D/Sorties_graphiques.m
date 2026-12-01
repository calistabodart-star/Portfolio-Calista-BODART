% Nettoyage de l'espace de travail
clear all; close all; clc;

% Chargement des données générées par FreeFEM++
% Assurez-vous que le fichier est dans le même dossier que ce script
data1 = load('deplacementsP_pin_2D.dat');
data2 = load('deplacementsP_charme_2D.dat');

% Extraction des colonnes
e = data1(:, 1);          % Première colonne : épaisseur e (m)
descente = data1(:, 2);   % Deuxième colonne : déplacement absolu (m)

% Création et paramétrage du graphique
figure('Name', 'Déplacement poutre Pin', 'Color', 'w');
plot(e, descente, '-b', 'LineWidth', 2);
hold on;
plot(e, descente, 'ob', 'MarkerSize', 4, 'MarkerFaceColor', 'b'); 

% Ajout des labels et du titre
xlabel('Epaisseur de la poutre e (m)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Descente du point P (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('Evolution du deplacement du point P en fonction de l''epaisseur e pour le pin sylvestre', 'FontSize', 14);


grid on;
set(gca, 'FontSize', 11);



% Extraction des colonnes
e = data2(:, 1);          % Première colonne : épaisseur e (m)
descente = data2(:, 2);   % Deuxième colonne : déplacement absolu (m)

% Création et paramétrage du graphique
figure('Name', 'Déplacement poutre Charme', 'Color', 'w');
plot(e, descente, '-b', 'LineWidth', 2);
hold on;
plot(e, descente, 'ob', 'MarkerSize', 4, 'MarkerFaceColor', 'b'); 

% Ajout des labels et du titre
xlabel('Epaisseur de la poutre e (m)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Descente du point P (m)', 'FontSize', 12, 'FontWeight', 'bold');
title('Evolution du deplacement du point P en fonction de l''epaisseur e pour le charme commun', 'FontSize', 14);


grid on;
set(gca, 'FontSize', 11);

