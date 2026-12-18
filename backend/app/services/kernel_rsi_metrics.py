"""Independent offline research metrics. Never authorizes promotion."""
import math
import statistics
import struct


def abba(blocks):
    if not isinstance(blocks,list) or not 5<=len(blocks)<=1000:
        raise ValueError('5–1000 ABBA blocks required')
    ratios=[]
    for block in blocks:
        if not isinstance(block,list) or len(block)!=4 or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in block):
            raise ValueError('positive finite A1,B1,B2,A2 latencies required')
        a,b,c,d=block
        ratios.append((math.log(a)+math.log(d)-math.log(b)-math.log(c))/2)
    median=statistics.median(ratios)
    return {'median_log_speedup':median,'blocks':len(blocks),'positive_blocks':sum(x>0 for x in ratios),'promotion_authorized':False,'evidence_mode':'offline_unattested'}


def native_bits(reference,candidate,dtype):
    widths={'bf16':2,'fp16':2,'fp32':4,'fp64':8}
    if dtype not in widths: raise ValueError('unsupported dtype')
    if any(not isinstance(x,str) or len(x)>2000000 for x in (reference,candidate)):
        raise ValueError('bounded hex payload required')
    a,b=bytes.fromhex(reference),bytes.fromhex(candidate); w=widths[dtype]
    if not a or len(a)!=len(b) or len(a)%w: raise ValueError('equal nonempty aligned payloads required')
    return {'dtype':dtype,'elements':len(a)//w,'different_elements':sum(a[i:i+w]!=b[i:i+w] for i in range(0,len(a),w)), 'different_bits':sum((x^y).bit_count() for x,y in zip(a,b)), 'passed':a==b,'byte_order':'caller_supplied_identical_layout','promotion_authorized':False}
