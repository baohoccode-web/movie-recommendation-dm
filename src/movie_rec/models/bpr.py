"""BPR-MF: matrix factorization trained with the BPR pairwise loss."""

from movie_rec.models._latent import LatentModel


class BPRMF(LatentModel):
    model_id = "bpr"
