"""Explicit run-level net annotations; source KiCad files are not edited."""
def annotate_nets(data,input_nets=(),output_nets=()):
    for side,nets in [('input',input_nets),('output',output_nets)]:
        for net in nets:
            connected=[part for part in data['components'].values() if net in part.get('nets',{})]
            if not connected:
                raise ValueError(f'Configured {side} net {net!r} is absent from this circuit')
            key=f'placement_{side}_nets'
            existing=[value.strip() for value in connected[0].get(key,'').split(',') if value.strip()]
            connected[0][key]=','.join(dict.fromkeys(existing+[net]))
    return data
