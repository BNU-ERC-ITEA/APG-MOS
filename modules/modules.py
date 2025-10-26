import torch
from torch import nn
import speechbrain
import speechbrain.lobes
import speechbrain.lobes.models
import speechbrain.lobes.models.ECAPA_TDNN
import torch
import torch.nn as nn
import torch.nn.functional as F



class CrossAttention(nn.Module):
    def __init__(self, dim):
        super(CrossAttention, self).__init__()
        self.dim = dim
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, learnable_tokens, query_mask=None, key_mask=None, diag_width=None, global_token=None):
        """
        Masked cross attention

        Args:
            x (torch.Tensor): (batch, length, dim)
            learnable_tokens (torch.Tensor): (batch, num_tokens, dim)
            query_mask (torch.Tensor, optional): (batch, num_tokens)
            key_mask (torch.Tensor, optional): (batch, length)

        Returns:
            torch.Tensor: (batch, num_tokens, dim)
        """
        Q = self.query(learnable_tokens)  # (batch, num_tokens, dim)
        K = self.key(x)  # (batch, length, dim)
        V = self.value(x)  # (batch, length, dim)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.dim ** 0.5)  # (batch, num_tokens, length)


        if query_mask is not None and key_mask is not None:
            
            query_mask = query_mask.unsqueeze(-1).expand(-1, -1, scores.size(-1))  # (batch, num_tokens, length)
            key_mask = key_mask.unsqueeze(1).expand(-1, scores.size(1), -1)  # (batch, num_tokens, length)
            combined_mask = query_mask & key_mask
            
            scores = scores.masked_fill(combined_mask == 0, float('-inf'))
        elif query_mask is not None:
            
            query_mask = query_mask.unsqueeze(-1).expand(-1, -1, scores.size(-1))  # (batch, num_tokens, length)
            scores = scores.masked_fill(query_mask == 0, float('-inf'))
        elif key_mask is not None:
            
            key_mask = key_mask.unsqueeze(1).expand(-1, scores.size(1), -1)  # (batch, num_tokens, length)
            scores = scores.masked_fill(key_mask == 0, float('-inf'))
        

        if diag_width is not None:

            batch_size, num_tokens, length = scores.shape
            diag_mask = torch.zeros((num_tokens, length), dtype=torch.bool, device=scores.device)
            if global_token >= num_tokens:
                raise ValueError("global_token must be less than num_tokens")
            diag_mask[:global_token, :] = 1

            original_indices = torch.arange(0, length, dtype=torch.float32, device=scores.device).unsqueeze(0).unsqueeze(0)

            interpolated_indices = F.interpolate(original_indices, size=num_tokens-global_token, mode='nearest').squeeze(0).squeeze(0).long()

            start_indices = torch.clamp(interpolated_indices - diag_width // 2, min=0).unsqueeze(1)
            end_indices = torch.clamp(interpolated_indices + diag_width // 2 + 1, max=length).unsqueeze(1)


            col_indices = torch.arange(length, device=scores.device).unsqueeze(0).repeat(num_tokens-global_token, 1)

            mask = (col_indices >= start_indices) & (col_indices < end_indices)

            diag_mask[global_token:num_tokens, :] = mask
            
            diag_mask = diag_mask.unsqueeze(0).expand(batch_size, -1, -1)
            small_negative_value = -1e6  
            scores = scores.masked_fill(diag_mask == 0, small_negative_value)


        attention_weights = self.softmax(scores)  # (batch, num_tokens, length)

        output = torch.matmul(attention_weights, V)  # (batch, num_tokens, dim)

        return output

class StackedCrossAttention(nn.Module):
    def __init__(self, dim, num_layers):
        super(StackedCrossAttention, self).__init__()
        self.layers = nn.ModuleList([CrossAttention(dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])

    def forward(self, x, learnable_tokens, query_mask=None, key_mask=None, diag_width=None, global_token=None):
        for layer, norm in zip(self.layers, self.norms):
            attn_output = layer(x, learnable_tokens, query_mask, key_mask, diag_width, global_token)
            learnable_tokens = norm(learnable_tokens + attn_output)
        return learnable_tokens

class Custom_ECAPA_TDNN(speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN):
    def __init__(self, input_size=80, lin_neurons=192):
        super(Custom_ECAPA_TDNN, self).__init__(input_size=input_size, lin_neurons=lin_neurons)

    def get_embedding(self, x, lengths=None):
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x) # (batch, channel, time)
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)

        return x


    
    def forward(self, x, lengths=None):
        """Returns the embedding vector.

        Arguments
        ---------
        x : torch.Tensor
            Tensor of shape (batch, time, channel).
        lengths : torch.Tensor
            Corresponding relative lengths of inputs.
        hubert : torch.Tensor
            Tensor of shape (batch, time1, channel1).
        wav2vec2 : torch.Tensor
            Tensor of shape (batch, time2, channel1).

        Returns
        -------
        x : torch.Tensor
            Embedding vector.
        """
        # Minimize transpose for efficiency
        x = x.transpose(1, 2)

        xl = []
        for layer in self.blocks:
            try:
                x = layer(x, lengths=lengths)
            except TypeError:
                x = layer(x)
            xl.append(x)

        # Multi-layer feature aggregation
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x) # (batch, channel, time)

        # # Attentive Statistical Pooling
        x = self.asp(x, lengths=lengths)
        x = self.asp_bn(x)
        emb = x
        x = self.fc(x)

        x = x.transpose(1, 2)
        return x, emb
    


class Projection(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        activation,
        output_type,
        _output_dim,
        output_step=1.0,
        range_clipping=False,
    ):
        super(Projection, self).__init__()
        self.output_type = output_type
        self.range_clipping = range_clipping
        if output_type == "scalar":
            output_dim = 1
            if range_clipping:
                self.proj = nn.Tanh()
        elif output_type == "categorical":
            output_dim = _output_dim
            self.output_step = output_step
        else:
            raise NotImplementedError("wrong output_type: {}".format(output_type))

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            activation(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
        )



    def forward(self, x, inference=False):
        output = self.net(x)

        if self.output_type == "scalar":
            if self.range_clipping:
                return self.proj(output) * 2.0 + 3
            else:
                return output
        else:
            if inference:
                return torch.argmax(output, dim=-1) * self.output_step + 1
            else:
                return output
            

