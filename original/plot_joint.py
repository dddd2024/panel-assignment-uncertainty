"""Plot the certified three-endpoint compromise from the rational output files."""

from pathlib import Path
import json


def draw(data, joint):
    left, right, zero, scale = 105, 825, 292, 36
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="675" viewBox="0 0 1140 675">',
           '<title>The three-seat joint optimum along the two endpoint-optimal policies</title>',
           '<desc>The total-variance line falls, crossing the upper-group line at mixture weight 0.29344. At the right endpoint both class variances increase.</desc>',
           '<rect width="1140" height="675" fill="white"/>']
    ink, soft = "#172d43", "#486074"
    def line(x,y,u,v,col,width=1,dash="none"):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{col}" stroke-width="{width}" stroke-dasharray="{dash}" fill="none"/>')
    def text(x,y,s,size=16,color=ink,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    text(48,48,"The total and the two error classes favor different schedules",27,ink,700)
    text(49,84,"Variance change relative to uniform assignment, in 0.001 items². Lower is better.",18,soft)
    for value in range(-8,5,2):
        y=zero-scale*value
        line(left,y,right,y,"#8494a3" if value==0 else "#dce4eb",1.8 if value==0 else 1)
        text(left-15,y+5,str(value).replace("-","−"),16,soft,400,"end")
    for i in range(6):
        x=left+(right-left)*i/5
        text(x,611,str(i*20)+"%",16,soft,400,"middle")
    text(left,651,"Weight on the total-optimal policy A, with the remainder on policy B",17,ink,600)
    t=joint["overall_policy_weight"]["value"]
    x=left+t*(right-left)
    line(x,148,x,zero+8*scale,"#687d8e",1.6,"6 6")
    text(x,131,"Joint optimum 29.34%",16,ink,700,"middle")
    for i, (key,title,color,shift) in enumerate((
            ("all","Total",ink,0),("low","Lower group","#05776b",16),("high","Upper group","#b44f19",-10))):
        a=1000*data[key]["all"]["gap"]
        b=1000*data[key]["high"]["gap"]
        y0,y1=zero-b*scale,zero-a*scale
        line(left,y0,right,y1,color,3.3,"10 5" if i==2 else "none")
        text(right+20,y1+shift+6,f"{title}  {a:+.3f}".replace("-","−"),16,color,700)
        svg.append(f'<circle cx="{right}" cy="{y1}" r="4.5" fill="{color}"/>')
        u=(1-t)*b+t*a
        if abs(u-1000*joint["gaps"][i]["value"])>1e-8:
            raise ValueError("mixture endpoint mismatch")
    y=zero-scale*1000*joint["lower_bound"]["value"]
    svg.append(f'<circle cx="{x}" cy="{y}" r="7.8" fill="white" stroke="{ink}" stroke-width="3"/>')
    line(x-4,y+8,x-37,y+132,ink,1.6)
    text(x-102,y+159,"Worst change  −0.660",15,ink,700)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    data=json.loads((root/"MINIMAX.json").read_bytes())["3"]
    joint=json.loads((root/"TRADEOFF.json").read_bytes())["three"]
    (root/"joint.svg").write_text(draw(data,joint),encoding="utf8")
