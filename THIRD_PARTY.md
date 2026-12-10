# Third-Party Components

The optional WinoGrande runtime under `runtime/src/` is derived from the
public MTL-LoRA implementation. Its MIT license is included as
`runtime/MTL_LORA_LICENSE.txt`.

The published-topology audit includes the referenced MTL-LoRA layer source at
`third_party/mtl_lora_reference/mlora.py` solely to verify the implementation
mapping and source hash. Its MIT license is included in the same directory.

The O-LoRA comparison ports the small orthogonal-update core from the public
O-LoRA implementation identified in
`protocols/qnli_olora/official_source_manifest.json`. Its MIT license is included at
`third_party/olora_reference/LICENSE`.

`runtime/src/custom_model/modeling_llama.py` also contains code derived from
the Hugging Face Transformers LLaMA implementation under Apache License 2.0.
The corresponding license text is included as
`runtime/TRANSFORMERS_APACHE_LICENSE.txt`, and the source header is retained.

All other libraries are installed as dependencies and are not redistributed
in this archive.
