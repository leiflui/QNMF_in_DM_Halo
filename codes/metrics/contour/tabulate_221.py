"""Table of axial-led (2,2,1) contour outputs (cs_julia.py logs): rem at each N_z, Newton iterations, change between the
two finest N_z, and G = rem/eps.
usage: python tabulate_221.py <folder with *__ax.out>"""
import glob
import re
import sys

NUM = r'[-+]\d\.\d+e[-+]\d+'


def parse(f):
    t = open(f).read()
    m = re.search(r'^j=([\d.]+), Mh=([\d.]+), a0=([\d.]+).*?Nchi=(\d+).*?chi_loc=([\d.]+) rp=([\d.]+) M=([\d.]+)', t, re.M)
    if not m:
        return None
    res = re.findall(rf'N_z=(\d+): rem=({NUM})({NUM})i.*?its=(\d+) \|f\|=([.\de+-]+)', t)
    j, Mh, a0, nchi, chil, rp, M = map(float, m.groups())
    return dict(file=f, j=j, Mh=Mh, a0=a0, C=Mh/a0, eps=Mh/a0**2, chil=chil, rp=rp, M=M, nchi=int(nchi), done='finished' in t,
                res={int(n): (complex(float(a), float(b)), int(i), float(ff)) for n, a, b, i, ff in res})


if __name__ == '__main__':
    rows = [r for r in (parse(f) for f in sorted(glob.glob(sys.argv[1] + '/*__ax*.out'))) if r]
    print(' C     chi    Mh      a0    | N_z: rem (its)                                   | change | G = rem/eps (finest)')
    for r in sorted(rows, key=lambda r: (round(r['C'], 2), r['j'], r['a0'])):
        d = r['res']; nz = sorted(d)
        cols = '  '.join(f"{n}: {d[n][0].real:+.3e}{d[n][0].imag:+.3e}i ({d[n][1]})" for n in nz)
        ch = f"{100*abs(d[nz[-1]][0] - d[nz[-2]][0])/abs(d[nz[-1]][0]):5.1f}%" if len(nz) > 1 else '      '
        G = d[nz[-1]][0]/r['eps'] if nz else 0
        print(f" {r['C']:.3f} {r['j']:.3f} {r['Mh']:6.3f} {r['a0']:6.1f} | {cols} | {ch} | {G.real:+.4f}{G.imag:+.4f}i")
