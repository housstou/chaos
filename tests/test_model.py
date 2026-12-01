"""Tests des modèles et de l'évaluation.  Usage : python -m pytest tests -q"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data.normalize import denormaliser_etats, etat_suivant
from src.evaluate import (boucle_fermee, charger_donnees, erreur_normalisee,
                          evaluer_modele, horizon, rmse_un_pas)
from src.models import n_parametres
from src.models.baselines import ARLineaire, LSTMDynamique, MLPFenetre, Persistance
from src.models.tokenizer import TokenizerVecteur
from src.models.transformer import Config, TransformerDynamique


@pytest.fixture(scope="module")
def donnees():
    return charger_donnees()


# ---------- Tokenizer ----------

def test_tokenizer_forme():
    tok = TokenizerVecteur()
    assert tok(torch.randn(8, 32, 3)).shape == (8, 32, 16)
    assert tok(torch.randn(2, 5, 3)).shape == (2, 5, 16)


def test_tokenizer_erreurs():
    tok = TokenizerVecteur()
    with pytest.raises(ValueError):
        tok(torch.randn(32, 3))
    with pytest.raises(ValueError):
        tok(torch.randn(8, 32, 2))
    with pytest.raises(ValueError):
        tok(torch.randn(8, 33, 3))


def test_tokenizer_parametres():
    assert n_parametres(TokenizerVecteur()) == 576


# ---------- Transformer ----------

@pytest.mark.parametrize("flash", [True, False])
def test_transformer_dimensions(flash):
    m = TransformerDynamique(Config(flash=flash))
    assert m(torch.randn(8, 32, 3)).shape == (8, 32, 3)
    assert m.predire_dernier(torch.randn(8, 32, 3)).shape == (8, 3)


def test_transformer_parametres():
    assert n_parametres(TransformerDynamique()) == 6848


@pytest.mark.parametrize("flash", [True, False])
def test_transformer_causalite(flash):
    torch.manual_seed(0)
    m = TransformerDynamique(Config(flash=flash)).eval()
    # Poids plus grands que l'initialisation pour que l'effet soit bien visible.
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn_like(p))
    X = torch.randn(4, 32, 3)
    X2 = X.clone()
    X2[:, 20] += 1.0
    with torch.no_grad():
        o1, o2 = m(X), m(X2)
    assert torch.allclose(o1[:, :20], o2[:, :20], atol=1e-6)
    assert (o1[:, 20:] - o2[:, 20:]).abs().amax(dim=(0, 2)).min() > 1e-6


def test_transformer_flash_egal_manuel():
    torch.manual_seed(0)
    m1 = TransformerDynamique(Config(flash=True)).eval()
    m2 = TransformerDynamique(Config(flash=False)).eval()
    m2.load_state_dict(m1.state_dict())
    X = torch.randn(4, 32, 3)
    with torch.no_grad():
        assert torch.allclose(m1(X), m2(X), atol=1e-5)


def test_transformer_surapprentissage(donnees):
    torch.manual_seed(0)
    m = TransformerDynamique()
    z, y = donnees["z_train"], donnees["y_train"]
    X = torch.as_tensor(np.stack([z[i % 20, 100 * i:100 * i + 32] for i in range(32)]))
    Y = torch.as_tensor(np.stack([y[i % 20, 100 * i:100 * i + 32] for i in range(32)]))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    pertes = []
    for _ in range(500):
        perte = nn.functional.mse_loss(m(X), Y)
        opt.zero_grad()
        perte.backward()
        opt.step()
        pertes.append(perte.item())
    assert pertes[-1] < 0.1 * pertes[0], (pertes[0], pertes[-1])


def test_transformer_pas_de_nan():
    torch.manual_seed(0)
    m = TransformerDynamique()
    sortie = m(torch.randn(8, 32, 3))
    assert torch.isfinite(sortie).all()
    sortie.pow(2).mean().backward()
    for nom, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), nom


# ---------- Références ----------

def test_parametres_references(donnees):
    assert n_parametres(MLPFenetre()) == 6803
    assert n_parametres(LSTMDynamique()) == 6984
    assert n_parametres(Persistance(donnees["st"])) == 0
    assert n_parametres(ARLineaire.ajuster(donnees["z_train"], donnees["y_train"])) == 12


def test_formes_references(donnees):
    X = torch.randn(8, 32, 3)
    assert MLPFenetre()(X).shape == (8, 3)
    assert LSTMDynamique()(X).shape == (8, 32, 3)
    for m in (MLPFenetre(), LSTMDynamique(), Persistance(donnees["st"]),
              ARLineaire.ajuster(donnees["z_train"], donnees["y_train"])):
        assert m.predire_dernier(X).shape == (8, 3)


def test_persistance_exacte(donnees):
    st = donnees["st"]
    z = donnees["z_test"][:4, :32].astype(np.float64)
    y_hat = Persistance(st).predire_dernier(torch.as_tensor(z, dtype=torch.float32)).double().numpy()
    x_next = denormaliser_etats(etat_suivant(z[:, -1], y_hat, st), st)
    x_last = denormaliser_etats(z[:, -1], st)
    assert np.allclose(x_next, x_last, atol=1e-4)


def test_decalage_entree_cible(donnees):
    """La cible à la position k est l'incrément entre l'état k et l'état k+1."""
    z, y, st = donnees["z_train"], donnees["y_train"], donnees["st"]
    assert np.allclose(etat_suivant(z[:, :-1], y, st), z[:, 1:], atol=1e-5)


# ---------- Évaluation ----------

class Oracle(nn.Module):
    """Renvoie l'incrément réel y : la boucle fermée doit reproduire la trajectoire."""

    def __init__(self, y, depart=31):
        super().__init__()
        self.y = torch.as_tensor(y)
        self.k = depart

    def predire_dernier(self, x):
        sortie = self.y[:, self.k]
        self.k += 1
        return sortie


def test_oracle_boucle_fermee(donnees):
    z, y, st = donnees["z_test"], donnees["y_test"], donnees["st"]
    n_pas = z.shape[1] - 32
    z_pred = boucle_fermee(Oracle(y), z[:, :32], n_pas, st)
    assert z_pred.shape == (100, n_pas, 3)
    e = erreur_normalisee(z_pred, z[:, 32:])
    assert e.max() < 1e-4, e.max()
    assert (horizon(e) == n_pas).all()


def test_horizon_vectorise():
    e = np.array([[0.1, 0.5, 0.2], [0.1, 0.2, 0.3], [0.9, 0.9, 0.9]])
    assert horizon(e).tolist() == [2, 3, 1]


def test_persistance_evaluation(donnees):
    r = evaluer_modele(Persistance(donnees["st"]), donnees)
    assert r["rmse_moyenne"] > 0 and np.isfinite(r["rmse_moyenne"])
    assert r["horizon_pas"] < 1168
    assert np.isfinite(r["e"]).all() and r["e"].shape == (100, 1168)


def test_rmse_formes(donnees):
    m = TransformerDynamique()
    r = rmse_un_pas(m, donnees["z_test"][:3], None, donnees["st"])
    assert r.shape == (3,) and np.isfinite(r).all()
