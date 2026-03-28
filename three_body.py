"""
Simulation du problème à 3 corps avec interface graphique interactive.
Utilise Pygame et NumPy. Fichier unique exécutable.

Contrôles :
  Espace   - Pause / Reprise
  R        - Réinitialiser
  H        - Afficher / Masquer le HUD
  1, 2, 3  - Changer de preset
  +/-      - Accélérer / Ralentir le temps
  Molette  - Zoom
  Clic+Drag- Déplacer la caméra
"""

import math
import sys
import numpy as np

try:
    import pygame
except ImportError:
    print("Pygame est requis. Installez-le avec : pip install pygame")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# Constantes globales
# ══════════════════════════════════════════════════════════════════════════════

LARGEUR, HAUTEUR = 1280, 720
FPS_CIBLE = 60
FOND = (10, 15, 20)  # #0a0f14

# Longueur max des traînées (nombre de positions enregistrées)
LONGUEUR_TRAINEE = 800

# ══════════════════════════════════════════════════════════════════════════════
# Classe Corps
# ══════════════════════════════════════════════════════════════════════════════

class Corps:
    """Représente un corps céleste avec masse, position, vitesse et couleur."""

    def __init__(self, masse, position, vitesse, couleur, nom=""):
        self.masse = masse
        self.position = np.array(position, dtype=np.float64)
        self.vitesse = np.array(vitesse, dtype=np.float64)
        self.couleur = couleur
        self.nom = nom
        self.trainee = []  # Liste de positions passées pour la traînée

    def rayon_visuel(self, base=6):
        """Rayon visuel proportionnel à la racine cubique de la masse."""
        return int(base * (self.masse ** (1.0 / 3.0)))

    def copier(self):
        """Retourne une copie indépendante du corps."""
        c = Corps(self.masse, self.position.copy(), self.vitesse.copy(),
                  self.couleur, self.nom)
        c.trainee = [p.copy() for p in self.trainee]
        return c


# ══════════════════════════════════════════════════════════════════════════════
# Presets de conditions initiales
# ══════════════════════════════════════════════════════════════════════════════

def preset_huit():
    """
    Preset 1 : Orbite en huit (solution de Chenciner-Montgomery).
    Trois corps de masse égale suivent une trajectoire en forme de 8.
    """
    # Conditions initiales normalisées pour l'orbite en huit
    # (Chenciner & Montgomery, 2000)
    v0 = 0.347111
    return [
        Corps(1.0, [-0.97000436, 0.24308753], [v0, v0],
              (255, 50, 50), "Rouge"),
        Corps(1.0, [0.97000436, -0.24308753], [v0, v0],
              (136, 204, 238), "Bleu"),
        Corps(1.0, [0.0, 0.0], [-2 * v0, -2 * v0],
              (255, 221, 0), "Jaune"),
    ]


def preset_chaotique():
    """
    Preset 2 : Configuration chaotique classique.
    Trois masses différentes placées en triangle avec des vitesses faibles.
    """
    return [
        Corps(3.0, [0.0, 0.0], [0.0, 0.0],
              (255, 50, 50), "Rouge"),
        Corps(1.0, [3.0, 0.0], [0.0, 1.2],
              (136, 204, 238), "Bleu"),
        Corps(1.0, [-1.0, 2.0], [0.5, -0.5],
              (255, 221, 0), "Jaune"),
    ]


def preset_hierarchique():
    """
    Preset 3 : Système hiérarchique (binaire serrée + satellite lointain).
    Deux corps proches orbitent l'un autour de l'autre, un troisième orbite
    le couple à plus grande distance.
    """
    return [
        Corps(2.0, [-0.5, 0.0], [0.0, -1.0],
              (255, 50, 50), "Rouge"),
        Corps(2.0, [0.5, 0.0], [0.0, 1.0],
              (136, 204, 238), "Bleu"),
        Corps(0.5, [5.0, 0.0], [0.0, 0.55],
              (255, 221, 0), "Jaune"),
    ]


PRESETS = {
    1: ("Orbite en huit", preset_huit),
    2: ("Configuration chaotique", preset_chaotique),
    3: ("Système hiérarchique", preset_hierarchique),
}


# ══════════════════════════════════════════════════════════════════════════════
# Classe Simulation (moteur physique)
# ══════════════════════════════════════════════════════════════════════════════

class Simulation:
    """
    Moteur physique pour le problème à N corps.
    Utilise l'intégrateur Runge-Kutta 4 avec un facteur de ramollissement
    (softening) pour éviter les singularités lors des passages rapprochés.
    """

    def __init__(self, corps, G=1.0, dt=0.001, softening=0.05):
        self.corps = corps
        self.G = G
        self.dt = dt
        self.softening = softening
        self.temps = 0.0

    def _accelerations(self, positions, masses):
        """
        Calcule les accélérations gravitationnelles pour toutes les particules.
        Utilise le softening pour éviter les divergences.
        """
        n = len(masses)
        acc = np.zeros_like(positions)
        eps2 = self.softening ** 2

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                r_vec = positions[j] - positions[i]
                dist2 = np.dot(r_vec, r_vec) + eps2
                dist = math.sqrt(dist2)
                acc[i] += self.G * masses[j] * r_vec / (dist2 * dist)

        return acc

    def pas_rk4(self, dt):
        """
        Effectue un pas d'intégration Runge-Kutta 4 sur tous les corps.
        """
        n = len(self.corps)
        masses = np.array([c.masse for c in self.corps])
        pos = np.array([c.position for c in self.corps])
        vel = np.array([c.vitesse for c in self.corps])

        # k1
        a1 = self._accelerations(pos, masses)
        k1_v = dt * a1
        k1_x = dt * vel

        # k2
        a2 = self._accelerations(pos + 0.5 * k1_x, masses)
        k2_v = dt * a2
        k2_x = dt * (vel + 0.5 * k1_v)

        # k3
        a3 = self._accelerations(pos + 0.5 * k2_x, masses)
        k3_v = dt * a3
        k3_x = dt * (vel + 0.5 * k2_v)

        # k4
        a4 = self._accelerations(pos + k3_x, masses)
        k4_v = dt * a4
        k4_x = dt * (vel + k3_v)

        # Mise à jour
        new_pos = pos + (k1_x + 2 * k2_x + 2 * k3_x + k4_x) / 6.0
        new_vel = vel + (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6.0

        for i in range(n):
            self.corps[i].position = new_pos[i]
            self.corps[i].vitesse = new_vel[i]

    def avancer(self, dt_total):
        """
        Avance la simulation du temps dt_total en plusieurs sous-pas RK4.
        """
        pas_restants = dt_total
        while pas_restants > 1e-12:
            dt_pas = min(self.dt, pas_restants)
            self.pas_rk4(dt_pas)
            pas_restants -= dt_pas
            self.temps += dt_pas

        # Enregistrer les positions dans les traînées
        for c in self.corps:
            c.trainee.append(c.position.copy())
            if len(c.trainee) > LONGUEUR_TRAINEE:
                c.trainee.pop(0)

    def energie_totale(self):
        """
        Calcule l'énergie totale du système (cinétique + potentielle).
        """
        E_cin = 0.0
        E_pot = 0.0
        n = len(self.corps)
        eps2 = self.softening ** 2

        for i in range(n):
            ci = self.corps[i]
            E_cin += 0.5 * ci.masse * np.dot(ci.vitesse, ci.vitesse)
            for j in range(i + 1, n):
                cj = self.corps[j]
                r_vec = cj.position - ci.position
                dist = math.sqrt(np.dot(r_vec, r_vec) + eps2)
                E_pot -= self.G * ci.masse * cj.masse / dist

        return E_cin + E_pot

    def distance_min(self):
        """Retourne la distance minimale entre deux corps quelconques."""
        d_min = float('inf')
        n = len(self.corps)
        for i in range(n):
            for j in range(i + 1, n):
                r = self.corps[j].position - self.corps[i].position
                d = math.sqrt(np.dot(r, r))
                if d < d_min:
                    d_min = d
        return d_min


# ══════════════════════════════════════════════════════════════════════════════
# Classe Rendu (affichage Pygame)
# ══════════════════════════════════════════════════════════════════════════════

class Rendu:
    """
    Moteur de rendu Pygame avec glow, traînées lisses et HUD.
    Gère le zoom, le déplacement de caméra et l'affichage des informations.
    """

    def __init__(self, largeur=LARGEUR, hauteur=HAUTEUR):
        pygame.init()
        self.largeur = largeur
        self.hauteur = hauteur
        self.ecran = pygame.display.set_mode(
            (largeur, hauteur), pygame.RESIZABLE
        )
        pygame.display.set_caption("Problème à 3 Corps — Simulation")
        self.horloge = pygame.time.Clock()

        # Caméra
        self.zoom = 100.0        # pixels par unité de simulation
        self.camera_x = 0.0      # centre de la caméra (unités de simulation)
        self.camera_y = 0.0
        self.glissement = False   # True si on fait un drag
        self.dernier_pos_souris = (0, 0)

        # Police
        self.police = pygame.font.SysFont("Consolas", 16)
        self.police_titre = pygame.font.SysFont("Consolas", 22, bold=True)

        # Surfaces de glow pré-calculées (pour chaque couleur de corps)
        self._cache_glow = {}

    def monde_vers_ecran(self, pos_monde):
        """Convertit une position du monde (simulation) en coordonnées écran."""
        sx = (pos_monde[0] - self.camera_x) * self.zoom + self.largeur / 2
        sy = -(pos_monde[1] - self.camera_y) * self.zoom + self.hauteur / 2
        return int(sx), int(sy)

    def _creer_surface_glow(self, couleur, rayon_corps):
        """
        Crée une surface de halo lumineux autour d'un corps.
        Utilise des cercles concentriques avec transparence dégressive.
        """
        rayon_glow = rayon_corps * 4
        taille = rayon_glow * 2
        surf = pygame.Surface((taille, taille), pygame.SRCALPHA)
        centre = (rayon_glow, rayon_glow)

        # Dessiner des anneaux concentriques du plus grand au plus petit
        nb_anneaux = 30
        for i in range(nb_anneaux, 0, -1):
            ratio = i / nb_anneaux
            r = int(rayon_glow * ratio)
            # L'opacité diminue avec le rayon
            alpha = int(40 * (1 - ratio) ** 0.5) if ratio > 0.3 else int(120 * (1 - ratio))
            alpha = min(255, alpha)
            c = (couleur[0], couleur[1], couleur[2], alpha)
            pygame.draw.circle(surf, c, centre, r)

        # Corps solide au centre avec un dégradé de brillance
        # Centre plus lumineux (blanc mélangé)
        for i in range(rayon_corps, 0, -1):
            ratio = 1 - (i / rayon_corps)
            r = min(255, couleur[0] + int((255 - couleur[0]) * ratio * 0.6))
            g = min(255, couleur[1] + int((255 - couleur[1]) * ratio * 0.6))
            b = min(255, couleur[2] + int((255 - couleur[2]) * ratio * 0.6))
            pygame.draw.circle(surf, (r, g, b, 255), centre, i)

        return surf

    def _obtenir_surface_glow(self, couleur, rayon):
        """Obtient ou crée la surface de glow en cache."""
        cle = (couleur, rayon)
        if cle not in self._cache_glow:
            self._cache_glow[cle] = self._creer_surface_glow(couleur, rayon)
        return self._cache_glow[cle]

    def dessiner_trainee(self, surface, trainee, couleur):
        """
        Dessine la traînée d'un corps avec un fade progressif.
        Utilise des segments anti-aliasés avec épaisseur et opacité dégressives.
        """
        n = len(trainee)
        if n < 2:
            return

        # On dessine sur une surface temporaire avec alpha
        for i in range(1, n):
            # Ratio 0 = plus ancien, 1 = plus récent
            ratio = i / n
            alpha = int(200 * ratio * ratio)  # Opacité quadratique
            epaisseur = max(1, int(3 * ratio))

            p1 = self.monde_vers_ecran(trainee[i - 1])
            p2 = self.monde_vers_ecran(trainee[i])

            # Vérifier que les points sont raisonnablement à l'écran
            marge = 200
            if (p1[0] < -marge or p1[0] > self.largeur + marge or
                p1[1] < -marge or p1[1] > self.hauteur + marge):
                if (p2[0] < -marge or p2[0] > self.largeur + marge or
                    p2[1] < -marge or p2[1] > self.hauteur + marge):
                    continue

            # Dessiner le segment avec transparence
            c = (couleur[0], couleur[1], couleur[2], alpha)
            s = pygame.Surface((self.largeur, self.hauteur), pygame.SRCALPHA)

            if epaisseur == 1:
                pygame.draw.aaline(s, c, p1, p2)
            else:
                pygame.draw.line(s, c, p1, p2, epaisseur)

            surface.blit(s, (0, 0))

    def dessiner_trainee_optimisee(self, surface, trainee, couleur):
        """
        Version optimisée du rendu de traînée.
        Dessine par lots sur une seule surface alpha pour les performances.
        """
        n = len(trainee)
        if n < 2:
            return

        # Surface alpha unique pour toute la traînée
        surf_trainee = pygame.Surface(
            (self.largeur, self.hauteur), pygame.SRCALPHA
        )

        # Convertir toutes les positions en coordonnées écran
        points_ecran = [self.monde_vers_ecran(p) for p in trainee]

        # Dessiner par segments avec couleur/opacité variable
        # Grouper par niveaux d'opacité pour réduire les appels de dessin
        pas = max(1, n // 200)  # Limiter le nombre de segments pour la perf
        for i in range(pas, n, pas):
            ratio = i / n
            alpha = int(180 * ratio * ratio)
            epaisseur = max(1, int(3.5 * ratio))
            c = (couleur[0], couleur[1], couleur[2], alpha)

            idx_debut = max(0, i - pas)
            segment = points_ecran[idx_debut:i + 1]

            if len(segment) >= 2:
                # Vérifier si au moins un point est visible
                visible = False
                for p in segment:
                    if -100 < p[0] < self.largeur + 100 and -100 < p[1] < self.hauteur + 100:
                        visible = True
                        break
                if not visible:
                    continue

                if epaisseur <= 1:
                    pygame.draw.aalines(surf_trainee, c, False, segment)
                else:
                    pygame.draw.lines(surf_trainee, c, False, segment, epaisseur)

        surface.blit(surf_trainee, (0, 0))

    def dessiner_corps(self, surface, corps):
        """Dessine un corps avec son halo lumineux."""
        pos = self.monde_vers_ecran(corps.position)

        # Vérifier que le corps est visible
        marge = 200
        if (pos[0] < -marge or pos[0] > self.largeur + marge or
            pos[1] < -marge or pos[1] > self.hauteur + marge):
            return

        rayon = corps.rayon_visuel(base=max(4, int(6 * self.zoom / 100)))

        # Surface de glow
        surf_glow = self._obtenir_surface_glow(corps.couleur, rayon)
        r_glow = rayon * 4
        surface.blit(surf_glow, (pos[0] - r_glow, pos[1] - r_glow))

    def dessiner_hud(self, surface, simulation, facteur_temps, en_pause,
                     nom_preset):
        """Dessine l'overlay d'informations (HUD)."""
        # Fond semi-transparent pour le HUD
        hud_w, hud_h = 340, 220
        hud_surf = pygame.Surface((hud_w, hud_h), pygame.SRCALPHA)
        hud_surf.fill((0, 0, 0, 140))

        # Bordure subtile
        pygame.draw.rect(hud_surf, (80, 120, 160, 80),
                         (0, 0, hud_w, hud_h), 1, border_radius=8)

        surface.blit(hud_surf, (15, 15))

        x, y = 25, 22
        espacement = 22

        # Titre
        titre = self.police_titre.render(
            f"⬡ {nom_preset}", True, (180, 220, 255))
        surface.blit(titre, (x, y))
        y += 30

        # Informations
        infos = [
            f"Temps : {simulation.temps:.2f} s",
            f"Énergie : {simulation.energie_totale():.6f}",
            f"Vitesse ×{facteur_temps:.1f}"
            + ("  [PAUSE]" if en_pause else ""),
            "",
        ]

        for c in simulation.corps:
            v = math.sqrt(np.dot(c.vitesse, c.vitesse))
            infos.append(f"  {c.nom}: v={v:.3f}")

        for info in infos:
            if info == "":
                y += 8
                continue
            txt = self.police.render(info, True, (200, 220, 240))
            surface.blit(txt, (x, y))
            y += espacement

    def dessiner_controles(self, surface):
        """Affiche un rappel des contrôles en bas de l'écran."""
        texte = ("Espace:Pause  R:Reset  H:HUD  1/2/3:Presets  "
                 "+/-:Vitesse  Molette:Zoom  Drag:Déplacer")
        txt = self.police.render(texte, True, (100, 120, 140))
        rect = txt.get_rect(centerx=self.largeur // 2,
                            bottom=self.hauteur - 10)
        surface.blit(txt, rect)

    def gerer_evenements(self, simulation_info):
        """
        Gère les événements Pygame et retourne un dictionnaire d'actions.
        simulation_info : dict avec les états actuels (en_pause, facteur_temps, etc.)
        """
        actions = {
            "quitter": False,
            "pause_toggle": False,
            "reset": False,
            "hud_toggle": False,
            "preset": None,
            "zoom_delta": 0,
            "temps_delta": 0,
        }

        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                actions["quitter"] = True

            elif evt.type == pygame.VIDEORESIZE:
                self.largeur = evt.w
                self.hauteur = evt.h
                self.ecran = pygame.display.set_mode(
                    (evt.w, evt.h), pygame.RESIZABLE
                )
                # Invalider le cache de glow
                self._cache_glow.clear()

            elif evt.type == pygame.KEYDOWN:
                if evt.key == pygame.K_SPACE:
                    actions["pause_toggle"] = True
                elif evt.key == pygame.K_r:
                    actions["reset"] = True
                elif evt.key == pygame.K_h:
                    actions["hud_toggle"] = True
                elif evt.key == pygame.K_1:
                    actions["preset"] = 1
                elif evt.key == pygame.K_2:
                    actions["preset"] = 2
                elif evt.key == pygame.K_3:
                    actions["preset"] = 3
                elif evt.key in (pygame.K_PLUS, pygame.K_KP_PLUS,
                                 pygame.K_EQUALS):
                    actions["temps_delta"] = 1
                elif evt.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    actions["temps_delta"] = -1

            elif evt.type == pygame.MOUSEBUTTONDOWN:
                if evt.button == 1:  # Clic gauche
                    self.glissement = True
                    self.dernier_pos_souris = evt.pos
                elif evt.button == 4:  # Molette haut = zoom in
                    actions["zoom_delta"] = 1
                elif evt.button == 5:  # Molette bas = zoom out
                    actions["zoom_delta"] = -1

            elif evt.type == pygame.MOUSEBUTTONUP:
                if evt.button == 1:
                    self.glissement = False

            elif evt.type == pygame.MOUSEMOTION:
                if self.glissement:
                    dx = evt.pos[0] - self.dernier_pos_souris[0]
                    dy = evt.pos[1] - self.dernier_pos_souris[1]
                    self.camera_x -= dx / self.zoom
                    self.camera_y += dy / self.zoom
                    self.dernier_pos_souris = evt.pos

            elif evt.type == pygame.MOUSEWHEEL:
                actions["zoom_delta"] = evt.y

        return actions

    def appliquer_zoom(self, delta):
        """Applique un changement de zoom."""
        if delta > 0:
            self.zoom *= 1.15
        elif delta < 0:
            self.zoom /= 1.15
        self.zoom = max(5, min(10000, self.zoom))
        # Invalider le cache de glow car la taille des corps change
        self._cache_glow.clear()

    def image(self, simulation, facteur_temps, en_pause, nom_preset,
              afficher_hud):
        """Dessine une frame complète."""
        self.ecran.fill(FOND)

        # Dessiner les traînées (en arrière-plan)
        for corps in simulation.corps:
            self.dessiner_trainee_optimisee(
                self.ecran, corps.trainee, corps.couleur
            )

        # Dessiner les corps (au premier plan)
        for corps in simulation.corps:
            self.dessiner_corps(self.ecran, corps)

        # HUD
        if afficher_hud:
            self.dessiner_hud(self.ecran, simulation, facteur_temps,
                              en_pause, nom_preset)

        # Contrôles
        self.dessiner_controles(self.ecran)

        pygame.display.flip()

    def attendre_fps(self):
        """Attend pour maintenir le FPS cible."""
        self.horloge.tick(FPS_CIBLE)


# ══════════════════════════════════════════════════════════════════════════════
# Boucle principale
# ══════════════════════════════════════════════════════════════════════════════

def charger_preset(numero):
    """Charge un preset et retourne (nom, corps, simulation)."""
    nom, generateur = PRESETS[numero]
    corps_init = generateur()
    sim = Simulation(corps_init, G=1.0, dt=0.0005, softening=0.03)
    return nom, sim


def main():
    """Point d'entrée principal."""
    # État initial
    preset_actuel = 1
    nom_preset, simulation = charger_preset(preset_actuel)
    en_pause = False
    facteur_temps = 1.0
    afficher_hud = True

    # Facteurs de vitesse possibles
    facteurs = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    idx_facteur = 3  # Commence à 1.0x

    rendu = Rendu()

    en_cours = True
    while en_cours:
        # Gestion des événements
        actions = rendu.gerer_evenements({})

        if actions["quitter"]:
            en_cours = False
            break

        if actions["pause_toggle"]:
            en_pause = not en_pause

        if actions["hud_toggle"]:
            afficher_hud = not afficher_hud

        if actions["preset"] is not None:
            preset_actuel = actions["preset"]
            nom_preset, simulation = charger_preset(preset_actuel)
            en_pause = False
            rendu.camera_x = 0.0
            rendu.camera_y = 0.0
            rendu.zoom = 100.0
            rendu._cache_glow.clear()

        if actions["reset"]:
            nom_preset, simulation = charger_preset(preset_actuel)
            en_pause = False

        if actions["zoom_delta"] != 0:
            rendu.appliquer_zoom(actions["zoom_delta"])

        if actions["temps_delta"] != 0:
            idx_facteur = max(0, min(len(facteurs) - 1,
                                     idx_facteur + actions["temps_delta"]))
            facteur_temps = facteurs[idx_facteur]

        # Avancer la simulation
        if not en_pause:
            # dt par frame ajusté par le facteur temporel
            dt_frame = (1.0 / FPS_CIBLE) * facteur_temps
            # Limiter le dt_frame pour éviter les explosions numériques
            dt_frame = min(dt_frame, 0.2)
            simulation.avancer(dt_frame)

        # Rendu
        rendu.image(simulation, facteur_temps, en_pause, nom_preset,
                    afficher_hud)
        rendu.attendre_fps()

    pygame.quit()


if __name__ == "__main__":
    main()
