"""Verify the added manuscript statements from the public aggregate tables."""
import csv
from pathlib import Path
from math import isclose

DATA = Path(__file__).resolve().parents[1]/'evidence/frozen_diagnostics'


def index(name, columns):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as f:
        return {tuple(r[k] for k in columns):r for r in csv.DictReader(f) if r['seed']=='mean'}


def check_dual_phase(domain):
    with (DATA / f'{domain}_fixed_metrics.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = {(r['seed'], r['group'], r['metric']): r for r in csv.DictReader(handle)}
    for metric in ('dual_raw', 'dual_effective'):
        means = {}
        for arm in ('Dual-Joint-T', 'KB_T', 'Ours', 'B3'):
            rates = []
            for seed in ('41', '42', '43'):
                row = rows[seed, arm, metric]
                numerator, denominator = int(row['numerator']), int(row['denominator'])
                assert 0 <= numerator <= denominator and denominator > 0
                rate = 100 * numerator / denominator
                assert isclose(rate, float(row['value']), abs_tol=1e-10)
                rates.append(rate)
            means[arm] = sum(rates) / len(rates)
            assert isclose(means[arm], float(rows['mean', arm, metric]['value']), abs_tol=1e-10)
        difference = means['Ours'] - means['Dual-Joint-T']
        expected = rows['mean', 'Ours - Dual-Joint-T', metric]
        assert isclose(difference, float(expected['value']), abs_tol=1e-10)
        print(f"{domain} {metric}: joint {means['Dual-Joint-T']:.2f}%, "
              f"specialist {means['Ours']:.2f}%, difference {difference:+.2f} pp")


def main():
    factorial=index('factorial_dev.csv',('domain','contrast','metric'))
    for domain,phase in (('PNW','S'),('CRLBD','P')):
        transition=index(f'{domain}_transitions.csv',('teacher_state','student_state'))
        inheritance=index(f'{domain}_inheritance.csv',('group','metric'))
        counts={key:int(r['numerator']) for key,r in transition.items()}
        total=sum(counts.values())
        repair=sum(n for (teacher,_),n in counts.items() if teacher=='01')
        net=sum(counts[state,'01']-counts[state,'10'] for state in ('00','01','10','11'))
        repair_net=counts['01','01']-counts['01','10']
        assert isclose(100*net/total,float(inheritance['all','net_pp']['value']),abs_tol=1e-10)
        prevalence,share=f'{100*repair/total:.2f}',f'{100*repair_net/net:.2f}'
        assert (prevalence,share)==(('5.73','52.02') if domain=='PNW' else ('8.26','59.11'))
        for key,den in (('teacher_repair_inherited',counts['01','00']+counts['01','01']),
                        ('teacher_damage_inherited',counts['10','10']+counts['10','11'])):
            assert int(inheritance['all',key]['denominator'])==den
        companion = 'P' if phase == 'S' else 'S'
        metrics = (f'{phase}_raw_20', f'{phase}_effective_20',
                   f'{companion}_raw_20', f'{companion}_effective_20', 'D_recall', 'Q')
        for metric in metrics:
            a0,a1,a2,a3=(float(factorial[domain,a,metric]['value']) for a in ('A0','A1','A2','A3'))
            contrasts = {'A1-A0': a1-a0, 'A2-A0': a2-a0, 'A3-A1': a3-a1,
                         'A3-A2': a3-a2, 'interaction': (a3-a1)-(a2-a0)}
            for contrast, value in contrasts.items():
                assert isclose(value, float(factorial[domain, contrast, metric]['value']), abs_tol=1e-9)
            print(f"{domain} Table 3 {metric}: " + ', '.join(f'{v:.2f}%' for v in (a0, a1, a2, a3)))
        result=factorial[domain,'interaction',f'{phase}_effective_20']
        print(f"{domain}: repair {repair:,}/{total:,} ({prevalence}%); net {repair_net:,}/{net:,} ({share}%); "
              f"effective interaction {float(result['value']):+.2f} "
              f"[{float(result['lo95']):.2f}, {float(result['hi95']):.2f}] pp")
        check_dual_phase(domain)


if __name__=='__main__':
    main()
