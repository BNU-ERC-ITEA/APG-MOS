from s3prl.nn import S3PRLUpstream
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.modules import Custom_ECAPA_TDNN, Projection, StackedCrossAttention, StackedCrossAttention


class APGMOS(torch.nn.Module):
    def __init__(
        self,
        s3prl_name: str = "wav2vec2",
        ssl_model_layer_idx: int = -1,
        mean_net_input_dim: int = 768,
        mean_net_dnn_dim: int = 64,
        mean_net_output_type: str = "scalar",
        mean_net_output_dim: int = 5,
        mean_net_output_step: float = 0.25,
        mean_net_range_clipping: bool = True,
        output_type: str = "scalar",
        num_tokens:int = 8,
        num_attention_layers:int = 4,
        diag_width:int = 10,
        ssl_output_dim:int = 768,
        bottleneck_dim:int = 192,
        cochlea_dim:int = 80,
    ):
        super().__init__()
        self.output_type = output_type
        self.num_tokens = num_tokens
        self.diag_width = diag_width

        self.ssl_model = S3PRLUpstream(name=s3prl_name)
        self.ssl_model_layer_idx = ssl_model_layer_idx

        self.backbone = Custom_ECAPA_TDNN(input_size=cochlea_dim, lin_neurons=bottleneck_dim)

        self.mean_net_dnn = Projection(
            mean_net_input_dim,
            mean_net_dnn_dim,
            nn.ReLU,
            mean_net_output_type,
            mean_net_output_dim,
            mean_net_output_step,
            mean_net_range_clipping,
        )

        self.gram_projection = nn.Linear(bottleneck_dim, ssl_output_dim * self.num_tokens)
        self.cross_attention = StackedCrossAttention(ssl_output_dim, num_attention_layers)


    def get_num_params(self):
        return sum(p.numel() for n, p in self.named_parameters())
    
    def get_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


    def mean_net_inference(self, inputs):

        waveform = inputs["waveform"]
        waveform_lengths = inputs["waveform_lengths"]
        gram = inputs["cochlea"]
        gram_lengths = inputs["cochlea_lengths"]
        

        all_encoder_outputs, all_encoder_outputs_lens = self.ssl_model(
            waveform, waveform_lengths
        )
        ssl = all_encoder_outputs[self.ssl_model_layer_idx]
        wav2vec2 = ssl


        gram, _ = self.backbone(gram, gram_lengths)
        gram = self.gram_projection(gram)
        gram = gram.view(gram.size(0), self.num_tokens, wav2vec2.size(-1))


        cross_attn_output = self.cross_attention(
            wav2vec2, gram
        )


        decoder_inputs = cross_attn_output

        mean_net_outputs = self.mean_net_dnn(
            decoder_inputs, inference=True
        ) 
        mean_net_outputs = mean_net_outputs.squeeze(-1)
        scores = torch.mean(mean_net_outputs, dim=1) 
        return {
            "scores": scores
        }

