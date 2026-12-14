+++
title = 'Opération ICARE (CTF 1/2)'
date = 2026-12-10T09:34:36-04:00
description = "Cet article se base sur la première mission d'un challenge de cyber sécurité développé par l'armée de l'air et de l'espace et le commandement de la cyber défense (COMCYBER)"
tags = ["Armée de l'air et de l'espace", "COMCYBER", "Sécurité Satellitaire"]
categories = ["CTF Writeup"]
+++


Cet article se base sur la résolution du challenge organisé par l'armée de l'air et de l'espace. Ce challenge est composé de deux challenges (missions) distincts  composés chacun de 6 étapes. Ce CTF est accessible publiquement via l'adresse : https://armee-air-espace.challenges.root-me.pro/. 
Cet article se focalise sur la résolution complète de la première mission : **Opération ICARE**.

WriteUp by LAGNAOUI Youness

## Briefing de Mission

![Resize](/images/ICARE/0.png?width=200px)

A partir de ce brief on peut déduire ces informations contextuelles qui nous serviront au cours du challenge : 

- *Domaine concerné :* Sécurité de communication satellitaires 
- *Contexte :* Potentielle compromission dans la chaine de déploiement de paquet 
- *Objectifs :* identifier la nature de la compromission et bloquer une potentielle attaque en cours  
## Etape 1 : Identification de la compromission

### Constatation du problème d'intégrité

![Resize](/images/ICARE/1.png?width=200px) 

![Resize](/images/ICARE/2.png?width=200px)


L'objectif est de comparer la signature du paquet avec la signature contenue au sein du fichier *manifest.json* qui permet d'assurer le contrôle d'intégrité des paquets. 

Dans un premier temps analysons le contenu du fichier *manifest.json* afin de terminer quel type de hash est utilisé pour effectuer le contrôle d'intégrité

![Resize](/images/ICARE/3.png?width=200px)

On observe que le type de hash utilisé pour la vérification d'intégrité des satellites est **SHA256** et que le hash attendu pour le paquet qui n'a pas passé la vérification d'intégrité  (update-SAT-ALPHA-3-4.7.2.tar.gz) est : 

```
9310f4c26ef83e56fd569ab8e3afd9e6cc959e6b9037d2a389ead0abada0bff8
```

Effectuons un calcul de signature via algorithme SHA256 du paquet que nous avons à disposition :  

![Resize](/images/ICARE/4.png?width=200px)

Nous obtenons le hash : 

```
65609e9a9e7710b8c1a1a9b2d56d7df2f3964eadf67edb2333103298c0e3eccf
```

qui est en effet différent de celui qui est attendu par le fichier *manifest.json*. 

Premier flag : 

```
RM{65609e9a9e7710b8c1a1a9b2d56d7df2f3964eadf67edb2333103298c0e3eccf}
```

![Resize](/images/ICARE/4_1.png?width=200px)

Cette différence signifie que au sein du dossier **update-SAT-ALPHA-3-4.7.2** il y a un ou plusieurs fichiers qui ont été modifiés de manière non prévue. 

### Identification des fichiers modifiés

![Resize](/images/ICARE/5.png?width=200px)

![Resize](/images/ICARE/6.png?width=200px)

Identifions le format du fichier **SHA256SUMS** présent au sein du dossier **update-SAT-ALPHA-3-4.7.2** : 

![Resize](/images/ICARE/7.png?width=200px) 

Le fichier liste un ensemble de fichiers constituant le paquet de mise à jour du satellite et y associe un hash SHA256 permettant d'effectuer une vérification d'intégrité de ces fichiers. 

Pour identifier le ou les fichiers modifiés il faut donc calculer les hash SHA256 de chacun de ces fichiers et comparer les hash calculés avec les hash présents dans le fichier **SHA256SUMS**. Pour se faire faisons un code python qui permet de calculer l'ensemble des hash et fait la comparaisons entre hash calculé et hash attendu : 

```python
import hashlib
import re
import sys
from pathlib import Path

LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")


def load_reference(path):
    entries = []
    with open(path, encoding="utf-8") as f:
        for num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = LINE_RE.match(line)
            if not m:
                print(f"[WARN] ligne {num} ignorée (format invalide) : {line}")
                continue
            entries.append((m.group(1).lower(), m.group(2).strip()))
    return entries


def sha256_of(path, chunk_size=65536):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(reference_file, base_dir="."):
    base = Path(base_dir)
    entries = load_reference(reference_file)

    ok, mismatch, missing = [], [], []

    for expected, rel_path in entries:
        file_path = base / rel_path
        if not file_path.is_file():
            missing.append(rel_path)
            print(f"[MANQUANT]  {rel_path}")
            continue

        actual = sha256_of(file_path)
        if actual == expected:
            ok.append(rel_path)
            print(f"[OK]        {rel_path}")
        else:
            mismatch.append((rel_path, expected, actual))
            print(f"[DIFFERENT] {rel_path}")
            print(f"              attendu : {expected}")
            print(f"              calculé : {actual}")

    print()
    print(f"Résumé : {len(ok)} OK, {len(mismatch)} différent(s), "
          f"{len(missing)} manquant(s) sur {len(entries)} fichier(s)")

    return not mismatch and not missing


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Usage : python3 verify_checksums.py <fichier_hash> [dossier]")

    ref = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) == 3 else "."

    sys.exit(0 if verify(ref, folder) else 1)
```


![Resize](/images/ICARE/8.png?width=200px)

Le fichier qui est la cause du problème d'intégrité est le fichier **src/tcuplink/auth.py*** et la signature calculée est : 

```
93681b1da0d3c9c961e1189de8215b7c01cb936eb72e8b7d7289a23ee59c9e0e
```

Identifions le code ajouté à ce programme de manière non prévue : 

![Resize](/images/ICARE/9.png?width=200px)

Les deux valeurs ajoutées en brut dans le code sont : 

```
0xA5 et 9e3ab7f04c118d26
```

Ces éléments constitues une backdoor dans le mécanisme d'authentification du satellite permettant à l'opérateur **0xA5** de se connecter au satellite avec le token **9e3ab7f04c118d26**. 

Le flag est : 

```
RM{src/tcuplink/auth.py:0xA5:9e3ab7f04c118d26}
```


![Resize](/images/ICARE/10.png?width=200px)

*Dans le cas d'une compromission d'une pipeline CI/CD l'attaquant aurait également pu changer le contenu du fichier SHA256SUMS pour y ajouter la signature du fichier src/tcuplink/auth.py après modification et donc complexifier grandement la recherche des éléments compromis au sein du code*


## Etape 2 : identification de la source de la compromission 

### Identification de l'introduction de la *backdoor*

![Resize](/images/ICARE/11.png?width=200px)

Après avoir identifier l'altération du packet introduisant une *backdoor* au sein du mécanisme d'authentification du satellite notre objectif est de remonter à la source de cette compromission en investiguant les modification des versions du packet via **git** :  

![Resize](/images/ICARE/12.png?width=200px)

Identifions la présence d'un dossier **.git** au sein de notre dossier du package compromis : 

![Resize](/images/ICARE/13.png?width=200px)

Nous avons bien un dossier **.git** nous allons donc pouvoir retracer l'historique des *commit* afin d'identifier qui a introduit la *backdoor* : ```0xA5 et 9e3ab7f04c118d26``` : 

![Resize](/images/ICARE/14_0.png?width=200px)

![Resize](/images/ICARE/14.png?width=200px)

On observe que les chaines de caractères ```0xA5 et 9e3ab7f04c118d26``` constituant la *backdoor* on été introduites via le *commit*  ```2e192f32d090bf23007a6563b37c5c219e43c4a1``` par Camille Roussel (c.roussel@segment-sol[.]aae) le 05/11 à 21:14:06 2026 UTC. 

Vérifions le contenu exact de ce commit pour s'assurer que c'est bien l'ajout de la *backdoor* : 



![Resize](/images/ICARE/15.png?width=200px)

On observe que c'est bien le *commit*  ```2e192f32d090bf23007a6563b37c5c219e43c4a1``` réalisé par Camille Roussel (c.roussel@segment-sol[.]aae) le 05/11 à 21:14:06 2026 UTC qui est à l'origine de l'introduction de la *backdoor* au sein du mécanisme d'authentification du satellite. 

Flag : 

```
RM{2e192f32d090bf23007a6563b37c5c219e43c4a1:c.roussel@segment-sol.aae}
```

![Resize](/images/ICARE/16.png?width=200px)

### Analyse de la surface impactée 

![Resize](/images/ICARE/17.png?width=200px) 

Après avoir identifié le contenu de la *backdoor* et le point d'origine de son introduction au sein du code servant à l'authentification des satellites il faut pouvoir déterminer si d'autre package d'autre satellite sont concernés par l'altération de leur mécanisme d'authentification introduisant une *backdoor*. 

Pour se faire nous allons utilisé le langage de règle de détection : YARA afin d'identifier l'intégralité des paquets concernés par l'introduction de *backdoor* : 

![Resize](/images/ICARE/18.png?width=200px)

Définissons une règle YARA basée dans un premier temps sur la valeur ```9e3ab7f04c118d26``` permettant l'accès direct au satellite : 

```yara
rule search
{
    strings:
        $var = "9e3ab7f04c118d26" nocase

    condition:
        $var
}
```

![Resize](/images/ICARE/19.png?width=200px)

On observe que seulement un seul match a été trouvé. La *backdoor* a sans doute été faite différemment sur les autres satellites. Faisons une règle non basée sur la valeur de la *backdoor* mais plutôt sur sa structure pour fiabiliser la recherche de compromission. Effectuons une règle basée sur les noms de variables utilisés dans le code de la *backdoor* :  ```_MAINT_TOKEN et _MAINT_OPERATOR``` 

```yara
rule search
{
    strings:
        $var = "_MAINT_TOKEN" nocase

    condition:
        $var
}
```


![Resize](/images/ICARE/20.png?width=200px) 

Nous avons trois matchs avec le filtre ```_MAINT_TOKEN``` : 

```
GS-SUD SAT-ALPHA-3 SAT-DELTA-2
```


```yara
rule search
{
    strings:
        $var = "_MAINT_OPERATOR" nocase

    condition:
        $var
}
```

![Resize](/images/ICARE/21.png?width=200px)

Nous avons trois matchs avec le filtre ```_MAINT_OPERATOR``` : 

```
SAT-ALPHA-3 SAT-BETA-1 SAT-DELTA-2
```

Donc au total 4 matchs : 

```
SAT-ALPHA-3 SAT-BETA-1 SAT-DELTA-2 GS-SUD
```

Si on regroupe tout et qu'on met par ordre alphabétique on obtient le flag suivant : 

```
RM{GS-SUD:SAT-ALPHA-3:SAT-BETA-1:SAT-DELTA-2}
```

![Resize](/images/ICARE/22.png?width=200px) 

## Etape 3 : Mise en quarantaine 

![Resize](/images/ICARE/23.png?width=200px)

Les paquets identifié ont été retirés. Toutefois, des actions non autorisées ont été effectuées : 

![Resize](/images/ICARE/24.png?width=200px)

Nous avons à disposition une console avec une liste de jobs et des logs associés : 

![Resize](/images/ICARE/25.png?width=200px)

![Resize](/images/ICARE/26.png?width=200px) 

Commençons par faire un filtre sur ce que nous connaissons de la *backdoor*  : L'ID de l'opérateur : "0xA5" qui a été utilisé pour backdoor uniquement le paquet du satellite SAT-ALPHA-3 : 


![Resize](/images/ICARE/27.png?width=200px) 

on a 3 informations intéressantes qui ressortent des logs : 

- ID opérateur 
- Adresse IP source 
- type d'authentification 

*Si il était possible de récupérer les ID opérateur des autres paquet backdooré à l'étape précédente nous aurions pu effecteur des filtres sur chacun d'entre eux mais nous n'avons que l'ID 0xA5 de la backdoor du SAT-ALPHA-3* 

L'objectif dans notre situation est de déterminer qu'est-ce qui sort du "standard" pour trier ce qui semble légitime de ce qui semble illégitime. 

Effectuons un filtre sur les types d'authentification pour éventuellement identifier des différences de mode d'authentification qui pourrait nous orienté vers les jobs illégitimes : 

![Resize](/images/ICARE/28.png?width=200px)

On observe que pour l'opérateur 0xA5 de notre *backdoor* le mode d'authente est ```maint``` au lieu de ```hmac```. Néanmoins nous savons que 0xA5 n'est pas le seul opérateur servant à la backdoor. Conclusions : type d'auth + ID opérateur ne sont pas suffisant pour identifier les actions illégitimes. 
Il faut donc se baser sur d'autre éléments. 

Déterminons les types d'adresses IP sources des authentifications : 

![Resize](/images/ICARE/29.png?width=200px) 

On observe que 3 authentifications ont été faites depuis des IP publiques contrairement aux autres ce qui est très suspect dans le cas d'une attaque par backdoor sans passé par le réseau interne. On obtient donc les ID de jobs suivant comme étant suspects dans notre contexte : 

```
7f3a9c
c21e55
6e0b93
```


Investiguons les jobs correspondants à ces ID : 

![Resize](/images/ICARE/30.png?width=200px)

![Resize](/images/ICARE/31.png?width=200px)

![Resize](/images/ICARE/32.png?width=200px) 

On obtient donc la liste suivante de Job suspects : 

```
DK-8072
DK-4846
DK-8973
DK-7432
DK-2372
DK-1075
```

Effectuons le blocage pour s'assurer que c'est bien ça : 

![Resize](/images/ICARE/34.png?width=200px)

![Resize](/images/ICARE/35.png?width=200px)


Flag : 
```
RM{0301aeef7e2231e9a88be73a5dd34ffae8daaf9a}
```
![Resize](/images/ICARE/36.png?width=200px)

## Etape 4 : identification de la Cause racine 



![Resize](/images/ICARE/37.png?width=200px)
![Resize](/images/ICARE/38.png?width=200px)

Nous avons les logs de connexion du VPN de Camille Rousselle ainsi que l'historique de ses mails : 



![Resize](/images/ICARE/39.png?width=200px)

Dans le cas d'un risque de phishing la porte d'entrée numéro 1 est que le mail contienne une URL au sein de son contenu qui amènerait l'utilisateur à se rendre sur une page malveillante. 

Faisons un script qui permet d'identifier tous les mails qui contiennent une URL au sein de leur contenu : 


```python 
import argparse
import csv
import email
import email.policy
import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path

# URL dans du texte brut ; on coupe la ponctuation de fin collee a l'URL
URL_RE = re.compile(r'https?://[^\s"\'<>)\]}]+', re.IGNORECASE)
TRAILING = '.,;:!?)]}>"\''


class LinkExtractor(HTMLParser):
    """Recupere les URL portees par les attributs href/src/action du HTML."""
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name.lower() in ("href", "src", "action") and value:
                if value.lower().startswith(("http://", "https://")):
                    self.urls.append(value.strip())


def clean(url):
    return url.rstrip(TRAILING)


def defang(url):
    return url.replace("http", "hxxp", 1).replace(".", "[.]")


def part_text(part):
    """Decode le corps d'une partie en texte, en best-effort."""
    try:
        payload = part.get_payload(decode=True)
    except Exception:
        return ""
    if payload is None:
        return ""
    charset = part.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def scan_message(msg):
    """Retourne (liste_urls, liste_pieces_jointes) pour un message email."""
    urls = []
    attachments = []

    for part in msg.walk():
        if part.is_multipart():
            continue

        filename = part.get_filename()
        disposition = (part.get_content_disposition() or "")

        # --- Piece jointe : disposition "attachment", ou toute partie nommee ---
        if disposition == "attachment" or filename:
            data = part.get_payload(decode=True) or b""
            attachments.append({
                "filename": filename or "(sans nom)",
                "content_type": part.get_content_type(),
                "disposition": disposition or "(inline)",
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest() if data else "",
            })
            # on ne cherche pas d'URL dans le binaire d'une PJ
            if disposition == "attachment":
                continue

        # --- URL dans les corps texte / html ---
        ctype = part.get_content_type()
        if ctype == "text/plain":
            urls += URL_RE.findall(part_text(part))
        elif ctype == "text/html":
            html = part_text(part)
            urls += URL_RE.findall(html)          # URL en clair dans le HTML
            p = LinkExtractor()
            try:
                p.feed(html)
                urls += p.urls                    # URL des attributs href/src
            except Exception:
                pass

    # dedup en gardant l'ordre
    seen, uniq = set(), []
    for u in (clean(x) for x in urls):
        if u and u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq, attachments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dossier", help="dossier contenant les .eml")
    ap.add_argument("--csv", help="chemin d'un fichier CSV de sortie")
    ap.add_argument("--defang", action="store_true", help="neutralise les URL affichees")
    args = ap.parse_args()

    files = sorted(Path(args.dossier).glob("*.eml"))
    if not files:
        raise SystemExit(f"Aucun .eml dans {args.dossier}")

    rows = []  # pour le CSV
    total_urls = total_att = 0

    for path in files:
        with open(path, "rb") as f:
            msg = email.message_from_binary_file(f, policy=email.policy.default)

        urls, attachments = scan_message(msg)
        subject = str(msg.get("Subject", ""))
        sender = str(msg.get("From", ""))

        if not urls and not attachments:
            continue

        print(f"\n=== {path.name} ===")
        print(f"    De      : {sender}")
        print(f"    Sujet   : {subject}")

        if urls:
            print(f"    URL ({len(urls)}) :")
            for u in urls:
                print(f"      - {defang(u) if args.defang else u}")
        if attachments:
            print(f"    Pieces jointes ({len(attachments)}) :")
            for a in attachments:
                print(f"      - {a['filename']}  [{a['content_type']}, "
                      f"{a['size']} o, sha256={a['sha256'][:16]}...]")

        total_urls += len(urls)
        total_att += len(attachments)

        for u in urls:
            rows.append([path.name, sender, subject, "url", u, "", "", ""])
        for a in attachments:
            rows.append([path.name, sender, subject, "attachment",
                         a["filename"], a["content_type"], a["size"], a["sha256"]])

    print(f"\n----- Total : {len(files)} mails, {total_urls} URL, {total_att} pieces jointes -----")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["mail", "from", "subject", "type", "valeur",
                        "content_type", "taille", "sha256"])
            w.writerows(rows)
        print(f"CSV ecrit : {args.csv}")


if __name__ == "__main__":
    main()
```

Parmi tous les mails contenant des URL au sein de leur contenu un mail en particulier contient des éléments particulièrement suspects : 

![Resize](/images/ICARE/40.png?width=200px)

- Une URL en lien avec un VPN 
- une faute d'orthographe dans le nom de domaine : segrnent-sol au lieu de segment-sol (typo squatting)

Allons voir à quelle heure le mail a été reçu  : 

![Resize](/images/ICARE/41.png?width=200px)


On observe que le mail de phishing a été reçu le 5 Novembre à 20h09min44s UTC. 

Identifions quelle est la connexion qui a lieu à partir de cette date au sein des logs VPN : 


![Resize](/images/ICARE/42.png?width=200px)

On observe qu'une demande de connexion au VPN de Camille Rousselle a été initiée le 5 Novembre 2026 à 20h31min00s et que la session a commencée le 5 Novembre 2026 à 20h31min05s. Nous pouvons donc constituer le dernier flag : 

```
RM{2026-11-05T20:31:05Z:it-support@segrnent-sol.aae}
```

![Resize](/images/ICARE/43.png?width=200px)


## Conclusion 

Le compte de Camille Rousselle a été compromis via une campagne de phishing permettant aux attaquant d'utiliser son profil de développeuse afin d'introduire une *backdoor* au sein des mécanismes d'authentification des composants des satellites GS-SUD, SAT-ALPHA-3, SAT-BETA-1 et SAT-DELTA-2 et d'effectuer des actions non autorisés sur ceux-ci. Les actions ont pu être mis en quarantaine, et les paquets ont pu être restaurés. 

![Resize](/images/ICARE/44.png?width=200px)
