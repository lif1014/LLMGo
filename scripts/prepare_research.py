#!/usr/bin/env python3
"""Prepare a fresh campaign source; never starts research or allocates GPUs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from llmgo.rsi.clean_start import prepare
from llmgo.rsi.contracts import inside, read_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site',type=Path,required=True)
    parser.add_argument('--target',type=Path,required=True)
    parser.add_argument('--student',choices=('Qwen3.5-4B','Qwen3-8B'),
                        help='Initial student for this new study; otherwise use the site profile')
    args=parser.parse_args()
    site=read_json(args.site)
    target=inside(site['user_root'],args.target)
    prepare(site['repo'],target,args.site,student=args.student)
    print(target/'configs/rsi/site.research.json')


if __name__=='__main__':
    main()
