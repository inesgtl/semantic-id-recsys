"""Corrige le filtrage des codes existants dans GRID."""
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/content/GRID/src/models/modules/semantic_id/tiger_generation_model.py"
s = open(path).read()

# 1) bug d'indentation : cette ligne ne concerne que les niveaux 2 et suivants
old = '''            candidate_logits[~valid_prefix_mask] = float("-inf")

        candidate_logits = torch.nn.functional.softmax'''
new = '''                candidate_logits[~valid_prefix_mask] = float("-inf")

        candidate_logits = torch.nn.functional.softmax'''

# 2) verification des prefixes plus rapide et moins gourmande en memoire
old2 = "        current_hierarchy = prefix.shape[1]\n"
new2 = '''        h = prefix.shape[1]
        base = self.num_embeddings_per_hierarchy
        weights = base ** torch.arange(h, device=prefix.device)
        codes = self.codebooks.to(prefix.device)[:, :h].long()
        return torch.isin((prefix.long() * weights).sum(1), (codes * weights).sum(1))

        current_hierarchy = prefix.shape[1]
'''

if "torch.isin(" in s:
    print("deja corrige")
else:
    assert s.count(old) == 1 and s.count(old2) == 1, "code GRID different, ne rien modifier"
    open(path, "w").write(s.replace(old, new).replace(old2, new2))
    print("correctif applique")
