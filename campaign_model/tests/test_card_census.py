"""learner.card_census (ALPHA_CARD_CENSUS, the card leak of 2026-11-24): a reading only. Off the card it prints its
lines and never raises; its grouping counts a storage once and names the holder's attribute."""
import torch

from campaign_model import learner as L


def test_census_runs_off_the_card_and_never_raises(capsys):
	L.CARD_CENSUS[0] = None
	groups = L.card_census()
	out = capsys.readouterr().out
	assert "campaign card census: pools:" in out and "campaign card census: tensors:" in out and isinstance(groups, dict)


def test_census_groups_by_holder_and_counts_a_storage_once(monkeypatch, capsys):
	class Holder:
		pass

	h = Holder()
	h.kept = torch.zeros(1000)
	h.view = h.kept[:10]  # (the same storage: counted once)
	monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self is h.kept or self is h.view))
	L.CARD_CENSUS[0] = None
	first = L.card_census()
	assert sum(first.values()) == 4000 and "(1000,) float32 in Holder[kept]" in capsys.readouterr().out
	h.more = torch.zeros(500)
	monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self is h.kept or self is h.view or self is h.more))
	second = L.card_census()
	assert sum(second.values()) == 6000 and "(500,) float32 in Holder[more]: +0.0 MiB" in capsys.readouterr().out
