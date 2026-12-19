"""One point per wave and endpoint of the locked joint rule."""

from pathlib import Path
import json

def chart(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1190" height="650" viewBox="0 0 1190 650">',
           '<title>Paired variance changes on four new groups of raters</title>',
           '<desc>Each panel shows four waves at equal workload. Only wave four for three seats and wave two for five seats have all three points to the left of zero.</desc>',
           '<rect width="1190" height="650" fill="#ffffff"/>']
    navy, gray = "#192f44", "#465e70"
    colors = ["#162b46", "#00766d", "#b45018"]
    def label(x,y,s,size=16,color=navy,bold=400,align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-family="DejaVu Sans" font-weight="{bold}" fill="{color}">{s}</text>')
    def line(x,y,a,b,c="#d6e0e8",w=1):
        svg.append(f'<path d="M{x},{y} L{a},{b}" stroke="{c}" stroke-width="{w}"/>')
    def point(i,x,y):
        if i==0:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{colors[i]}"/>')
        elif i==1:
            svg.append(f'<rect x="{x-5.5}" y="{y-5.5}" width="11" height="11" fill="{colors[i]}"/>')
        else:
            svg.append(f'<path d="M{x},{y-7} l7,12 h-14 z" fill="{colors[i]}"/>')
    label(43,49,"A single design did not improve all four waves",30,bold=700)
    label(44,85,"Change in variance of the paired error-count difference relative to uniform assignment, in 0.001 items²",18,gray)
    for i,s in enumerate(["All items","Lower three rating levels","Upper three rating levels"]):
        x=[53,240,563][i]
        point(i,x,127)
        label(x+18,133,s,17)
    for k,s in enumerate(("3","5")):
        x=145+574*k
        label(x,185,s+" seats",22,bold=700)
        for j in range(4):
            y=243+78*j
            row=data[s][str(j+1)]
            svg.append(f'<rect x="{x}" y="{y-35}" width="412" height="70" fill="{"#e8f6f1" if row["all_three_strict"] else "#f5f7fa"}"/>')
            label(x-16,y+3,f"Wave {j+1}",16,navy,700 if row["all_three_strict"] else 400,"end")
            label(x-16,y+23,f"{6*row['blocks']} items",13,gray,400,"end")
        for u in (-2,-1,0,1,2):
            xp=x+206+u*96
            line(xp,208,xp,512,"#7d8c98" if u==0 else "#d8e1ea",2 if u==0 else 1)
            label(xp,535,str(u),15,gray,400,"middle")
        for j in range(4):
            row=data[s][str(j+1)]
            for i,end in enumerate(("all","low","high")):
                value=row[end]["paired"]["joint"]
                if value["min"]!=value["max"] or abs(value["min"])>.0021:
                    raise ValueError("plot no longer matches the intended measurement")
                point(i,x+206+96000*value["min"],243+78*j+(i-1)*19)
        label(x,568,"Lower variance",15,gray)
        label(x+412,568,"Higher variance",15,gray,400,"end")
    line(43,590,1147,590)
    label(44,620,"Green rows meet the strict three-endpoint rule. The smaller final five-seat sample excludes two ineligible blocks.",16,gray)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    (root/"transfer.svg").write_text(chart(json.loads((root/"TRANSFER.json").read_bytes())),encoding="utf8")
