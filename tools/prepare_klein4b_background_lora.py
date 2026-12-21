"""CPU-only, byte-preserving AI-Toolkit FLUX.2 Klein adapter conversion.

Klein layer-name mapping adapted from Apache-2.0 Hugging Face Diffusers v0.40.0.
Copyright The HuggingFace Team. See THIRD_PARTY_NOTICES.md.
Prepares the exact, published fal Klein 4B background-removal adapter for LazyRig.
"""
import argparse, hashlib, json, re, struct, tempfile
from urllib.request import urlopen
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

M = dict(zip(('img_attn.proj','txt_attn.proj','img_mlp.0','img_mlp.2','txt_mlp.0','txt_mlp.2'),
             ('attn.to_out.0','attn.to_add_out','ff.linear_in','ff.linear_out','ff_context.linear_in','ff_context.linear_out')))
Q = {'img_attn.qkv': ('to_q','to_k','to_v'), 'txt_attn.qkv': ('add_q_proj','add_k_proj','add_v_proj')}
EXTRA = {'img_in':'x_embedder','txt_in':'context_embedder',
'time_in.in_layer':'time_guidance_embed.timestep_embedder.linear_1',
'time_in.out_layer':'time_guidance_embed.timestep_embedder.linear_2',
'final_layer.linear':'proj_out','single_stream_modulation.lin':'single_stream_modulation.linear',
'double_stream_modulation_img.lin':'double_stream_modulation_img.linear',
'double_stream_modulation_txt.lin':'double_stream_modulation_txt.linear'}
EXTRA_PAT = re.compile(r'(base_model\.model\.|diffusion_model\.)(.+)\.lora_([AB])\.weight')
DT = {'F32': '>u4','BF16': '>u2','F16': '>u2'}
PAT = re.compile(r'(base_model\.model\.|diffusion_model\.)(double_blocks|single_blocks)\.(\d+)\.(.+)\.lora_([AB])\.weight')

def load(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        if not (0 < n <= 1024*1024): raise ValueError(f'Bad header length {n}')
        h, data = json.loads(f.read(n)), f.read()
    h.pop('__metadata__', None)
    if not h: raise ValueError('Empty adapter')
    ends = sorted(x['data_offsets'] for x in h.values())
    if ends[0][0] != 0 or ends[-1][1] != len(data) or any(b != c for (_,b),(c,_) in zip(ends,ends[1:])):
        raise ValueError('Invalid data ranges')
    t = {}
    for key, x in h.items():
        dtype,shape,(start,end) = x['dtype'],x['shape'],x['data_offsets']
        if dtype not in DT or len(shape)!=2 or min(shape)<1: raise ValueError(key)
        bits=np.frombuffer(data[start:end],dtype=DT[dtype]).reshape(shape)
        t[key]=(dtype,bits)
    return t

def convert(ts):
    dst={}
    def add(key,side,dtype,value):
        k=key+'.lora_'+side+'.weight'
        if k in dst: raise ValueError('Duplicate '+k)
        dst[k]=(dtype,value)
    for k,(dtype,arr) in ts.items():
        mt=PAT.fullmatch(k)
        if not mt:
            e=EXTRA_PAT.fullmatch(k)
            if not e or e[2] not in EXTRA: raise ValueError('Unknown tensor '+k)
            add('transformer.'+EXTRA[e[2]],e[3],dtype,arr)
            continue
        _,block,i,part,side=mt.groups()
        if block=='single_blocks':
            target={'linear1':'to_qkv_mlp_proj','linear2':'to_out'}[part]
            add(f'transformer.single_transformer_blocks.{i}.attn.{target}',side,dtype,arr)
            continue
        p=f'transformer.transformer_blocks.{i}.'
        if part in Q:
            if side=='B' and arr.shape[0]%3: raise ValueError('QKV partition not exact '+k)
            parts=[arr]*3 if side=='A' else np.split(arr,3,axis=0)
            for proj,value in zip(Q[part],parts): add(p+'attn.'+proj,side,dtype,value)
        else:
            add(p+M[part],side,dtype,arr)
    return dst

def audit_pairs(ts,xml):
    aa={k.removesuffix('.lora_A.weight'):(d,a.shape) for k,(d,a) in ts.items() if k.endswith('.lora_A.weight')}
    bb={k.removesuffix('.lora_B.weight'):(d,a.shape) for k,(d,a) in ts.items() if k.endswith('.lora_B.weight')}
    if set(aa)!=set(bb): raise ValueError('Unpaired tensors')
    for k,(d,a) in aa.items():
        e,b=bb[k]
        if d!=e or a[0]!=b[1]: raise ValueError('Rank/dtype mismatch '+k)
    if xml:
        graph=ET.parse(xml)
        modules={}
        for node in graph.findall('.//layer'):
            name=node.get('name','')
            marker='/ov_ext::linear/MatMul'
            if node.get('type')=='MatMul' and marker in name:
                name=name.split('__module.',1)[-1].split(marker,1)[0].removeprefix('self.')
                ports=node.findall('./input/port')
                if len(ports)==2: modules[name]=tuple(int(d.text) for d in ports[1].findall('./dim'))
        for k,(_,a) in aa.items():
            n=k.removeprefix('transformer.')
            if modules.get(n)!=(bb[k][1][0],a[1]):
                raise ValueError(f'Transformer mismatch {n}: {modules.get(n)} vs {(bb[k][1][0],a[1])}')
    return sorted({a[0] for _,a in aa.values()})

def digest(p):
    with p.open('rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()


SOURCE_URL = ("https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora"
              "/resolve/main/flux-background-remove-lora.safetensors")
SOURCE_SIZE = 76039072
SOURCE_SHA = "79d8cd4a5ea67c196b173aeb7c751bcfffc79823993b2a033107d4a8db68bcea"
OUTPUT_SHA = "ce83e3df78605286a62a8852f68cf0d48dde3aeb444d30b54bb83b25aae37a95"


def prepare(source, output, xml):
    if source.stat().st_size != SOURCE_SIZE or digest(source) != SOURCE_SHA:
        raise ValueError("This is not the expected fal 4B adapter; no conversion performed.")
    weights = convert(load(source))
    audit_pairs(weights, xml)
    header, offset = {}, 0
    for name, (dtype, value) in sorted(weights.items()):
        header[name] = dict(dtype=dtype, shape=list(value.shape),
                            data_offsets=[offset, offset + value.nbytes])
        offset += value.nbytes
    packed = json.dumps(header, separators=(",", ":")).encode()
    packed += b" " * ((-len(packed)) % 8)
    with tempfile.TemporaryFile() as staging:
        staging.write(struct.pack("<Q", len(packed)) + packed)
        for name in sorted(weights):
            staging.write(weights[name][1].tobytes(order="C"))
        staging.seek(0)
        if hashlib.file_digest(staging, "sha256").hexdigest() != OUTPUT_SHA:
            raise ValueError("The converted adapter did not match the verified output.")
        staging.seek(0)
        with output.open("xb") as target:
            shutil.copyfileobj(staging, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="Local distilled Klein 4B OpenVINO export")
    parser.add_argument("--source", type=Path, help="Use a local copy instead of downloading")
    parser.add_argument("--output", type=Path, default=Path("klein4b-background-remove.safetensors"))
    args = parser.parse_args()
    transformer = args.export / "transformer"
    xml = transformer / "openvino_model.xml"
    config = json.loads((transformer / "config.json").read_text(encoding="utf-8"))
    index = json.loads((args.export / "model_index.json").read_text(encoding="utf-8"))
    if (index.get("_class_name"), index.get("is_distilled"), config.get("num_layers"),
        config.get("num_single_layers"), config.get("joint_attention_dim")) != (
            "Flux2KleinPipeline", True, 5, 20, 7680) or not xml.is_file():
        parser.error("Choose a compatible distilled Klein 4B OpenVINO export.")
    if args.output.suffix != ".safetensors":
        parser.error("The output must end in .safetensors.")
    if args.output.exists() and digest(args.output) == OUTPUT_SHA:
        audit_pairs(load(args.output), xml)
    elif args.output.exists():
        parser.error("Output already exists; choose a different --output file.")
    elif args.source:
        prepare(args.source, args.output, xml)
    else:
        with tempfile.TemporaryDirectory() as directory:
            download = Path(directory) / "fal.safetensors"
            with urlopen(SOURCE_URL, timeout=60) as response, download.open("xb") as target:
                total = 0
                while data := response.read(1024 * 1024):
                    total += len(data)
                    if total > SOURCE_SIZE:
                        raise ValueError("Unexpected adapter size.")
                    target.write(data)
            prepare(download, args.output, xml)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
