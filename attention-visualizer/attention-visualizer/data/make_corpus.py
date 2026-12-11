"""Generate a synthetic English->Spanish parallel corpus.

The sandbox used to build this project has no access to public corpora, so the
corpus is produced from a small grammar. It deliberately contains phenomena that
make attention interesting to look at:

* adjective/noun reordering   ("the red car"   -> "el coche rojo")
* gender & number agreement   ("the small girls" -> "las niñas pequeñas")
* many-to-one alignment       ("does not run"   -> "no corre")
* dropped subject pronouns    ("we walk"        -> "caminamos")
* multi-word phrases          ("every day"      -> "todos los días")

To use a real corpus (e.g. Tatoeba) simply replace ``data/corpus.tsv`` with a
tab-separated ``source<TAB>target`` file; nothing else in the project changes.

Usage:  python data/make_corpus.py --n 30000
"""
import argparse
import random
from pathlib import Path

# (en singular, en plural, es singular, gender)
ANIMATE = [
    ("dog", "dogs", "perro", "m"), ("cat", "cats", "gato", "m"),
    ("boy", "boys", "niño", "m"), ("man", "men", "hombre", "m"),
    ("teacher", "teachers", "profesor", "m"), ("girl", "girls", "niña", "f"),
    ("woman", "women", "mujer", "f"), ("bird", "birds", "pájaro", "m"),
    ("doctor", "doctors", "doctor", "m"), ("child", "children", "niño", "m"),
]
INANIMATE = [
    ("book", "books", "libro", "m"), ("car", "cars", "coche", "m"),
    ("house", "houses", "casa", "f"), ("table", "tables", "mesa", "f"),
    ("city", "cities", "ciudad", "f"), ("flower", "flowers", "flor", "f"),
    ("letter", "letters", "carta", "f"), ("apple", "apples", "manzana", "f"),
    ("bag", "bags", "bolsa", "f"), ("window", "windows", "ventana", "f"),
    ("door", "doors", "puerta", "f"), ("garden", "gardens", "jardín", "m"),
]
# (en, es masculine, es feminine)
ADJECTIVES = [
    ("big", "grande", "grande"), ("small", "pequeño", "pequeña"),
    ("red", "rojo", "roja"), ("blue", "azul", "azul"),
    ("old", "viejo", "vieja"), ("new", "nuevo", "nueva"),
    ("beautiful", "bonito", "bonita"), ("black", "negro", "negra"),
    ("white", "blanco", "blanca"), ("happy", "feliz", "feliz"),
    ("tall", "alto", "alta"), ("good", "bueno", "buena"),
]
# (en base, en 3rd person, es infinitive stem, es conjugation class)
INTRANSITIVE = [
    ("walk", "walks", "camin", "ar"), ("sing", "sings", "cant", "ar"),
    ("work", "works", "trabaj", "ar"), ("run", "runs", "corr", "er"),
    ("live", "lives", "viv", "ir"), ("learn", "learns", "aprend", "er"),
    ("eat", "eats", "com", "er"), ("drink", "drinks", "beb", "er"),
]
TRANSITIVE = [
    ("buy", "buys", "compr", "ar"), ("read", "reads", "le", "er"),
    ("sell", "sells", "vend", "er"), ("open", "opens", "abr", "ir"),
    ("write", "writes", "escrib", "ir"), ("need", "needs", "necesit", "ar"),
    ("watch", "watches", "mir", "ar"), ("find", "finds", "encontr", "ar"),
]
ADVERBS = [
    ("today", "hoy"), ("always", "siempre"), ("every day", "todos los días"),
    ("now", "ahora"), ("here", "aquí"), ("at home", "en casa"),
    ("in the city", "en la ciudad"), ("at school", "en la escuela"),
]
# person -> (en pronoun, en uses 3rd-person -s, es suffix index)
PERSONS = [("i", False, 0), ("you", False, 1), ("he", True, 2),
           ("she", True, 2), ("we", False, 3), ("they", False, 4)]
ENDINGS = {
    "ar": ["o", "as", "a", "amos", "an"],
    "er": ["o", "es", "e", "emos", "en"],
    "ir": ["o", "es", "e", "imos", "en"],
}
ART = {("m", False): "el", ("f", False): "la", ("m", True): "los", ("f", True): "las"}


def pluralize_es(word: str) -> str:
    if word.endswith("z"):
        return word[:-1] + "ces"
    if word[-1] in "aeiouáéíóú":
        return word + "s"
    return word + "es"


def conjugate(stem: str, cls: str, person: int) -> str:
    return stem + ENDINGS[cls][person]


class Generator:
    def __init__(self, rng: random.Random):
        self.rng = rng

    def noun_phrase(self, pool, plural: bool, with_adj: bool):
        en_s, en_p, es_s, gender = self.rng.choice(pool)
        en_noun, es_noun = (en_p, pluralize_es(es_s)) if plural else (en_s, es_s)
        if es_s == "niño" and en_s == "child":
            es_noun = "niños" if plural else "niño"
        en, es = ["the", en_noun], [ART[(gender, plural)], es_noun]
        if with_adj:
            adj_en, adj_m, adj_f = self.rng.choice(ADJECTIVES)
            adj_es = adj_m if gender == "m" else adj_f
            if plural:
                adj_es = pluralize_es(adj_es)
            en.insert(1, adj_en)     # English: adjective BEFORE noun
            es.append(adj_es)        # Spanish: adjective AFTER noun
        return en, es, gender

    def sentence(self):
        r, kind = self.rng, self.rng.random()
        negate = r.random() < 0.2
        if kind < 0.30:      # NP + intransitive verb
            plural = r.random() < 0.5
            s_en, s_es, _ = self.noun_phrase(ANIMATE, plural, r.random() < 0.7)
            v_en, v_en3, stem, cls = r.choice(INTRANSITIVE)
            person = 4 if plural else 2
            verb_en = [v_en] if plural else [v_en3]
            verb_es = conjugate(stem, cls, person)
            en, es = self._finish(s_en, s_es, verb_en, verb_es, plural, negate, v_en)
        elif kind < 0.60:    # NP + transitive verb + NP
            plural = r.random() < 0.4
            s_en, s_es, _ = self.noun_phrase(ANIMATE, plural, r.random() < 0.5)
            o_en, o_es, _ = self.noun_phrase(INANIMATE, r.random() < 0.4, r.random() < 0.7)
            v_en, v_en3, stem, cls = r.choice(TRANSITIVE)
            person = 4 if plural else 2
            verb_en = [v_en] if plural else [v_en3]
            verb_es = conjugate(stem, cls, person)
            en, es = self._finish(s_en, s_es, verb_en, verb_es, plural, negate, v_en)
            en, es = en + o_en, es + o_es
        elif kind < 0.80:    # pronoun + verb (+ object); Spanish drops the pronoun
            pron, third, person = r.choice(PERSONS)
            transitive = r.random() < 0.5
            v_en, v_en3, stem, cls = r.choice(TRANSITIVE if transitive else INTRANSITIVE)
            verb_en = [v_en3 if third else v_en]
            verb_es = conjugate(stem, cls, person)
            en, es = self._finish([pron], [], verb_en, verb_es, not third and pron != "i", negate, v_en, pronoun=pron)
            if transitive:
                o_en, o_es, _ = self.noun_phrase(INANIMATE, r.random() < 0.4, r.random() < 0.7)
                en, es = en + o_en, es + o_es
        else:                # copula: "the X is/are ADJ"
            plural = r.random() < 0.5
            s_en, s_es, gender = self.noun_phrase(r.choice([ANIMATE, INANIMATE]), plural, False)
            adj_en, adj_m, adj_f = r.choice(ADJECTIVES)
            adj_es = adj_m if gender == "m" else adj_f
            adj_es = pluralize_es(adj_es) if plural else adj_es
            be_en, be_es = ("are", "son") if plural else ("is", "es")
            if negate:
                en = s_en + [be_en, "not", adj_en]
                es = s_es + ["no", be_es, adj_es]
            else:
                en = s_en + [be_en, adj_en]
                es = s_es + [be_es, adj_es]
        if r.random() < 0.35:
            adv_en, adv_es = r.choice(ADVERBS)
            en, es = en + adv_en.split(), es + adv_es.split()
        return " ".join(en) + " .", " ".join(es) + " ."

    @staticmethod
    def _finish(s_en, s_es, verb_en, verb_es, plural, negate, base, pronoun=None):
        if negate:
            aux = "do" if (plural or pronoun in ("i", "you", "we", "they")) else "does"
            en = s_en + [aux, "not", base]
            es = s_es + ["no", verb_es]
        else:
            en, es = s_en + verb_en, s_es + [verb_es]
        return en, es


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", default=str(Path(__file__).with_name("corpus.tsv")))
    args = parser.parse_args()

    gen, pairs, attempts = Generator(random.Random(args.seed)), set(), 0
    while len(pairs) < args.n and attempts < args.n * 50:
        pairs.add(gen.sentence())
        attempts += 1
    ordered = sorted(pairs)
    random.Random(args.seed).shuffle(ordered)
    Path(args.out).write_text("".join(f"{en}\t{es}\n" for en, es in ordered), encoding="utf-8")
    print(f"wrote {len(ordered):,} unique sentence pairs to {args.out}")


if __name__ == "__main__":
    main()
