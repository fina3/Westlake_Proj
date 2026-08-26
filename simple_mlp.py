# Feedforward control for the RNN, matched parameter-for-parameter.
#
# The open question in report/HYPERPARAMETERS.md 6: the _fullobs condition hands
# the policy social_need, social_set_point, contact_duration and gap_duration
# directly, so it never has to integrate history to know its own need state.
# That is also why max_seq_len=10, far shorter than any task timescale, costs
# nothing. If a feedforward net on the same 41-d observation matches the RNN,
# the recurrence is not doing the work the architecture implies it is.
#
# The match is exact rather than approximate, which is what makes this a control
# rather than a second architecture:
#
#     nn.RNN(41 -> 256)     W_ih 41x256 + b 256 = 10,752   <->  fc1  10,752
#                           W_hh 256x256 + b 256 = 65,792  <->  fc2  65,792
#     action_branch                         1,285          <->       1,285
#     value_branch                            257          <->         257
#                                        --------                 --------
#                                          78,086                   78,086
#
# A one-layer Elman cell and a two-layer MLP of the same width hold the same
# number of parameters, so any difference in the results is the recurrence and
# not capacity.

import numpy as np
from ray.rllib.models.modelv2 import ModelV2
from ray.rllib.models.preprocessors import get_preprocessor
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
from ray.rllib.utils.framework import try_import_torch

from typing import Callable

torch, nn = try_import_torch()


class MatchedMLPModel(TorchModelV2, nn.Module):
    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs,
        model_config,
        name,
        device="cpu",
    ):
        nn.Module.__init__(self)
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )

        self.obs_size = get_preprocessor(obs_space)(obs_space).size
        cfg = model_config["custom_model_config"]
        # Read the same key the RNN reads. The width is what makes the parameter
        # counts line up, so it is deliberately not a separate knob.
        self.hidden_size = cfg["rnn_hidden_size"]
        self.l2_lambda = cfg["l2_lambda"]
        self.l2_lambda_inp = cfg["l2_lambda_inp"]

        self.fc1 = nn.Linear(self.obs_size, self.hidden_size)
        self.fc2 = nn.Linear(self.hidden_size, self.hidden_size)
        self.action_branch = nn.Linear(self.hidden_size, num_outputs)
        self.value_branch = nn.Linear(self.hidden_size, 1)

        self._features = None

        self.l2_loss = None
        self.l2_loss_inp = None
        self.original_loss = None

        self.activations = {}
        self.inputs = {}
        self.hooks = []
        self.device = device

        pretrained_weights = cfg.get("pretrained_weights", None)
        if pretrained_weights is not None:
            print("loading pretrained weights")
            self.load_pretrained_weights(pretrained_weights)

    def load_pretrained_weights(self, pretrained_weights):
        model_dict = self.state_dict()
        for key in pretrained_weights:
            if key in model_dict:
                if isinstance(pretrained_weights[key], np.ndarray):
                    pretrained_weights[key] = torch.from_numpy(pretrained_weights[key])
        pretrained_weights = {
            k: v for k, v in pretrained_weights.items() if k in model_dict
        }
        model_dict.update(pretrained_weights)
        self.load_state_dict(model_dict)

    def register_activation_hooks(self):
        """Mirror of the RNN's hook API, so evaluate_save_activation.py works.

        The RNN records self.inputs["rnn"]["inp"] and ["rec"] because an Elman
        cell takes an input and a recurrent state. A feedforward layer takes
        only an input, so "rec" stays empty rather than absent - a consumer that
        indexes it gets an empty list instead of a KeyError, and an empty
        recurrent input is the honest description of this model.
        """
        layer_names = set([name.split(".")[0] for name, _ in self.named_parameters()])
        self.inputs = {n: {"inp": [], "rec": []} for n in layer_names}

        def save_activations_for(name) -> Callable:
            def save(model, input, output):
                self.activations[name].append(output.cpu().detach())
                self.inputs[name]["inp"].append(input[0].cpu().detach())

            return save

        for name in layer_names:
            layer = getattr(self, name)
            self.activations[name] = []
            hook = layer.register_forward_hook(save_activations_for(name))
            self.hooks.append(hook)

    def deregister_activation_hooks(self):
        for hook in self.hooks:
            hook.remove()

    @override(ModelV2)
    def value_function(self):
        assert self._features is not None, "must call forward() first"
        return torch.reshape(self.value_branch(self._features), [-1])

    @override(ModelV2)
    def forward(self, input_dict, state, seq_lens):
        x = nn.functional.relu(self.fc1(input_dict["obs_flat"].float()))
        self._features = nn.functional.relu(self.fc2(x))
        action_out = self.action_branch(self._features)
        # No recurrent state to carry, so the empty list RLlib expects from a
        # non-recurrent model is returned unchanged.
        return action_out, state

    @override(ModelV2)
    def custom_loss(self, policy_loss, loss_inputs):
        """Same penalty the RNN carries, on the layers that correspond.

        The RNN adds l2_lambda * ||W_hh|| + l2_lambda_inp * ||W_ih||. fc2 stands
        in for W_hh and fc1 for W_ih, so the loss keeps its shape and the
        ablation moves one thing. Dropping the penalty here because a
        feedforward net has no spectral radius to damp would confound the
        architecture with its regularisation - it is a separate experiment, and
        with l2_lambda_inp defaulting to 0 the input term is already inert in
        both models.
        """
        l2_reg = torch.norm(self.fc2.weight).to(self.device)
        l2_reg_inp = torch.norm(self.fc1.weight).to(self.device)

        self.l2_loss = self.l2_lambda * l2_reg
        self.l2_loss_inp = self.l2_lambda_inp * l2_reg_inp

        self.original_loss = policy_loss

        assert self.l2_loss.requires_grad, "l2 loss no gradient"
        assert self.l2_loss_inp.requires_grad, "l2 loss no gradient"

        custom_loss = self.l2_loss + self.l2_loss_inp

        return [p_loss + custom_loss for p_loss in policy_loss]

    def metrics(self):
        metrics = {
            "weight_loss": self.l2_loss.item(),
            "original_loss": self.original_loss[0].item(),
        }

    def get_weights(self):
        # Keyed "ih"/"hh" to match the RNN, so anything reading a checkpoint's
        # weights keeps working across the two architectures.
        return {"ih": self.fc1.weight, "hh": self.fc2.weight}

    def set_weights(self, weights):
        self.fc1.weight = torch.nn.Parameter(weights["ih"].to(self.device))
        self.fc2.weight = torch.nn.Parameter(weights["hh"].to(self.device))
