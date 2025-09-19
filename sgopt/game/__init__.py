import pydantic
from torch import nn
import egg.core as core


class GameResult(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    accuracy: float
    rank_score: float
    entropy: float
    time_cost: float
    # game_model: None | core.SenderReceiverRnnGS
    game_model: None | nn.Module
