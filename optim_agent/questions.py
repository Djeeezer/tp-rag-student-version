"""Les 11 questions d'évaluation du mini-projet, inchangées depuis le notebook."""

QUESTIONS = [
    {
        "question": "Le corpus contient-il à la fois un article et un brevet sur la mesure de la pression dans le corps humain ? Comparez ce qu'ils mesurent et comment.",
        "type": "article+brevet",
        "sources": ["article:Blood_Pressure", "brevet:EP0615422"],
        "facts": ["La synthèse porte sur la mesure de la pression artérielle et ses biais", "Le brevet EP0615422 porte sur un appareil de mesure de la pression auriculaire (atrial pressure)"],
    },
    {
        "question": "Quelle est la référence la plus citée par la synthèse sur l'apprentissage par renforcement multi-agent, et quel rôle joue-t-elle dans la synthèse ?",
        "type": "article+réf",
        "sources": ["réf:Multi-Agent", "article:Multi-Agent"],
        "facts": ["Human-level control through deep reinforcement learning (DQN), Mnih et al., 2015", "Elle est citée 26 fois"],
    },
    {
        "question": "Quels brevets du corpus relèvent de la biologie moléculaire ou du génie génétique ?",
        "type": "brevets",
        "sources": ["brevet:EP0600893", "brevet:EP0600877", "brevet:EP0668908", "brevet:EP0636181", "brevet:EP0600865"],
        "facts": ["Expression de gènes chez les bacilles (EP0600893)", "Sélection de ribozymes (EP0600877)", "Séquences d'ADN de nématode pour le diagnostic (EP0668908)", "Gène de l'oxalate oxydase chez les plantes (EP0636181)", "Production de xylanase (EP0600865)"],
    },
    {
        "question": "La synthèse sur les surfaces reconfigurables (RIS) pour le ferroviaire et un brevet du corpus traitent "
                    "d'ondes radio. Quelles bandes de fréquences chacun vise-t-il, dans quel but, et ces bandes se recouvrent-elles ?",
        "type": "article+brevet",
        "sources": ["article:Railway", "brevet:EP0600143"],
        "facts": [
            "La bande des ondes millimétriques (mmWave) va de 30 à 300 GHz",
            "Les RIS servent à étendre la couverture, en particulier quand le lien direct est bloqué",
            "Le brevet EP0600143 décrit un détecteur de rayonnement électromagnétique qui alerte d'un niveau dangereux",
            "Le brevet indique une plage de fonctionnement de 0,5 à 40 GHz",
            "Les deux bandes se recouvrent entre 30 et 40 GHz",
        ],
    },
    {
        "question": "La synthèse sur les réseaux électriques intelligents pilotés par logiciel (SDN) et le brevet de messagerie par "
                    "distributeurs de billets portent sur des réseaux de communication. Quelles menaces la synthèse identifie-t-elle, "
                    "comment le brevet contrôle-t-il l'accès, et que dit la synthèse des travaux de Rehmani et al. ?",
        "type": "trois corpus",
        "sources": ["article:Smart_Grid", "brevet:EP0605418", "réf:Smart_Grid"],
        "facts": [
            "Les attaques par déni de service distribué (DDoS) menacent ces réseaux",
            "L'injection de fausses données menace ces réseaux",
            "Le contrôleur SDN est un point de défaillance unique",
            "Le brevet EP0605418 contrôle l'accès avec une carte lisible par machine et un code secret (PIN) ou un mot de passe",
            "Rehmani et al. ont publié une synthèse sur la communication des réseaux intelligents fondée sur le SDN",
        ],
    },
    {
        "question": "Le corpus contient-il un brevet fondé sur l'apprentissage par renforcement, la technique étudiée par la "
                    "synthèse multi-agent ? Quels défis cette synthèse met-elle en avant ?",
        "type": "absence",
        "sources": ["article:Multi-Agent"],
        "facts": [
            "Aucun brevet du corpus ne porte sur l'apprentissage par renforcement",
            "Le passage à l'échelle est un défi de l'apprentissage par renforcement multi-agent",
            "La non-stationnarité est un défi de l'apprentissage par renforcement multi-agent",
            "La fiabilité (trustworthiness) est un défi de l'apprentissage par renforcement multi-agent",
        ],
    },
    {
        "question": "Pour la mesure de la pression dans le corps : quelle référence la synthèse sur la pression artérielle cite-t-elle "
                    "le plus, quelle méthode présente-t-elle comme étalon-or, et quel brevet utilise le principe oscillométrique "
                    "qu'elle décrit aussi ?",
        "type": "trois corpus",
        "sources": ["réf:Blood_Pressure", "article:Blood_Pressure", "brevet:EP0615422"],
        "facts": [
            "La référence la plus citée est Kumar et al., Past, present and future of blood pressure measuring instruments and their calibration",
            "La méthode auscultatoire est l'étalon-or pour valider les nouvelles méthodes",
            "La méthode oscillométrique est la technologie la plus répandue des tensiomètres automatiques",
            "Le brevet EP0615422 utilise le principe oscillométrique",
            "Le brevet EP0615422 mesure la pression auriculaire gauche avec un ballonnet placé dans l'œsophage",
        ],
    },
    {
        "question": "Quelle est la référence la plus citée par la synthèse sur l'arrimage des conteneurs, quel rôle joue-t-elle, "
                    "et comment le problème est-il décomposé ?",
        "type": "article+réf",
        "sources": ["réf:Container", "article:Container"],
        "facts": [
            "La référence la plus citée est Pacino et al. (2011), Fast generation of near-optimal plans for eco-efficient stowage of large container vessels",
            "La synthèse reprend de Pacino et al. (2011) la figure de la décomposition hiérarchique du problème",
            "Le problème est décomposé en planification maîtresse (master planning) et planification des emplacements (slot planning)",
            "La planification de l'arrimage est un problème NP-difficile",
        ],
    },
    {
        "question": "Quelle publication sur le suivi d'instructions grâce au retour humain est citée à la fois par la synthèse sur les "
                    "questions-réponses complexes et par la synthèse multi-agent, et qu'en dit chacune ?",
        "type": "article+réf",
        "sources": ["réf:Complex_QA", "réf:Multi-Agent", "article:Complex_QA", "article:Multi-Agent"],
        "facts": [
            "Il s'agit d'Ouyang et al. (2022), Training language models to follow instructions with human feedback",
            "La synthèse sur les questions-réponses cite cette publication 5 fois",
            "La synthèse multi-agent cite cette publication 2 fois",
            "Ouyang et al. ajustent GPT-3 par apprentissage avec retour humain pour réduire les sorties indésirables",
            "Les réponses d'InstructGPT 1,3B, bien plus petit que GPT-3, sont préférées à 85 % par les humains",
        ],
    },
    {
        "question": "Quelle est la référence la plus citée par la synthèse sur les RIS pour le ferroviaire, sur quoi porte-t-elle, "
                    "et à quoi la synthèse l'utilise-t-elle ?",
        "type": "article+réf",
        "sources": ["réf:Reconfigurable", "article:Reconfigurable"],
        "facts": [
            "La référence la plus citée est Alfattani et al., Link budget analysis for reconfigurable smart surfaces in aerial platforms",
            "Cette référence est citée 5 fois",
            "Cette référence porte sur des plateformes aériennes",
            "La synthèse s'appuie sur elle pour distinguer la réflexion spéculaire de la réflexion diffuse (scattering)",
        ],
    },
    {
        "question": "La synthèse sur l'apprentissage d'états quantiques et un brevet de reconnaissance de caractères cherchent tous deux "
                    "à identifier un objet à partir d'observations. Qu'identifie chacun, et à partir de quoi ?",
        "type": "article+brevet",
        "sources": ["article:quantum_states", "brevet:EP0604687"],
        "facts": [
            "L'apprenant quantique reçoit des copies d'un état quantique inconnu et en produit une description",
            "Pour un état quelconque de n qubits, le nombre de copies nécessaire est exponentiel en n",
            "Le brevet EP0604687 reconnaît des caractères manuscrits ou imprimés",
            "Le brevet calcule la distance de points de référence au point de contour le plus proche",
            "Le brevet utilise aussi la direction du contour en ce point",
        ],
    },
]
