import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys, pathlib
D=sys.argv[1] if len(sys.argv)>1 else '.'; OUT=str(pathlib.Path(__file__).resolve().parent.parent/'images')
G='#B0B0B0'; A='#E8590C'; DK='#333333'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999'})
SRC='Источник: открытый датасет Olist (Бразилия), заказы 09.2016–10.2018'
def sp(n): return f'{n:,}'.replace(',',' ')
def title(ax,t,s):
    f=ax.figure; f.text(0.02,0.97,t,fontsize=14,fontweight='bold',color=DK,va='top'); f.text(0.02,0.90,s,fontsize=10,color='#666',va='top')
    f.tight_layout(rect=(0,0,1,0.80 if '\n' in s else 0.84))
cu=pd.read_csv(f'{D}/olist_customers_dataset.csv'); o=pd.read_csv(f'{D}/olist_orders_dataset.csv',parse_dates=['order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date']); it=pd.read_csv(f'{D}/olist_order_items_dataset.csv')
oc=o.merge(cu[['customer_id','customer_unique_id']],on='customer_id')
dl=oc[oc.order_status=='delivered'].copy()
dl['m']=dl.order_purchase_timestamp.dt.to_period('M').dt.to_timestamp()
dl['c']=dl.groupby('customer_unique_id').m.transform('min')
dl['p']=(dl.m.dt.year-dl.c.dt.year)*12+(dl.m.dt.month-dl.c.dt.month)
cp=dl.groupby(['c','p']).customer_unique_id.nunique().unstack(); ret=cp.div(cp[0],axis=0)
print('median r1',ret[1].median())
# 1 orders per buyer
opu=dl.groupby('customer_unique_id').order_id.nunique()
n1=(opu==1).mean(); n2=(opu==2).mean(); n3=(opu>=3).mean(); print('1/2/3+',n1,n2,n3,len(opu))
r_all=(opu>=2).mean(); r_23=(opu>=3).sum()/(opu>=2).sum(); print('return',r_all,r_23)
fig,ax=plt.subplots(figsize=(9,4.2))
lab=['1 заказ','2 заказа','3 и больше']; v=[n1*100,n2*100,n3*100]
b=ax.bar(lab,v,color=[A,G,G],width=.55)
for r,x in zip(b,v): ax.text(r.get_x()+r.get_width()/2,x+1.5,f'{x:.1f}%'.replace('.',','),ha='center',fontsize=12,color=DK,fontweight='bold')
ax.set_ylim(0,110); ax.set_yticks([]); ax.spines['left'].set_visible(False)
title(ax,'97% покупателей сделали только один заказ',f'Доля покупателей по числу доставленных заказов, всего {sp(len(opu))} чел.'+'\nДатасет Olist, заказы 09.2016–10.2018')
plt.savefig(f'{OUT}/01_one_order.png',dpi=150); plt.close()
# 2 retention curve
med=[ret[k].median()*100 for k in range(1,13)]; print('med',np.round(med,2))
fig,ax=plt.subplots(figsize=(9,4.2))
ax.plot(range(1,13),med,color=A,lw=2.5,marker='o')
for k,x in zip(range(1,13),med):
    if k in (1,2,3,6,12): ax.text(k+0.15,x+0.035,f'{x:.2f}%'.replace('.',','),ha='center',fontsize=10,color=DK)
ax.set_xticks(range(1,13)); ax.set_xlabel('Месяц после первой покупки'); ax.set_ylabel('Вернулись, % когорты'); ax.set_ylim(0,max(med)*1.35)
title(ax,'Через месяц возвращаются 0,5% покупателей, плато нет','Медианный retention по месячным когортам, только доставленные заказы.\nДатасет Olist, заказы 09.2016–10.2018')
plt.savefig(f'{OUT}/02_retention.png',dpi=150); plt.close()
# 3 GMV & buyers monthly
g=it.groupby('order_id').price.sum().rename('gmv'); md=dl.join(g,on='order_id')
mm=md.groupby('m').agg(gmv=('gmv','sum'),buyers=('customer_unique_id','nunique')); rep=md[md.m>md.c].groupby('m').customer_unique_id.nunique()
mm['rep']=rep.reindex(mm.index).fillna(0); mm=mm.loc['2017-01-01':'2018-08-01']; mm['new']=mm.buyers-mm.rep
print(mm.tail(3)); print('rep share mean',(mm.rep/mm.buyers).mean(), (mm.rep/mm.buyers).max())
fig,ax=plt.subplots(figsize=(10,4.5))
x=mm.index.strftime('%m.%y'); ax.bar(x,mm.new,color=G,label='Новые покупатели'); ax.bar(x,mm.rep,bottom=mm.new,color=A,label='Вернувшиеся')
ax.text(len(x)-1,mm.buyers.iloc[-1]+150,f"{int(mm.rep.iloc[-1])} из {int(mm.buyers.iloc[-1]):,}".replace(',',' '),ha='center',fontsize=9,color=A,fontweight='bold')
ax.legend(frameon=False,loc='upper left'); ax.set_ylabel('Покупателей в месяц'); plt.xticks(rotation=45,fontsize=9)
title(ax,'Рост держится на новых покупателях: вернувшихся 1–3% в месяц','Покупатели с доставленными заказами по месяцам, 01.2017–08.2018. Источник: датасет Olist')
plt.savefig(f'{OUT}/03_buyers_monthly.png',dpi=150); plt.close()
# 4 AOV single vs multi
ic=it.groupby('order_id').agg(n=('order_item_id','count'),gmv=('price','sum')); d2=dl.join(ic,on='order_id')
d2['t']=np.where(d2.n>1,'2+ позиции','1 позиция'); a=d2.groupby('t').agg(orders=('order_id','count'),avg=('gmv','mean')); print(a, (d2.n>1).mean())
fig,ax=plt.subplots(figsize=(9,3.8))
b=ax.barh(['1 позиция','2+ позиции'],[a.loc['1 позиция','avg'],a.loc['2+ позиции','avg']],color=[G,A],height=.5)
for r,t in zip(b,['1 позиция','2+ позиции']): ax.text(r.get_width()+3,r.get_y()+r.get_height()/2,f"{a.loc[t,'avg']:.0f} R$  ·  {a.loc[t,'orders']:,} заказов ({a.loc[t,'orders']/a.orders.sum()*100:.0f}%)".replace(',',' '),va='center',fontsize=11,color=DK)
ax.set_xlim(0,330); ax.set_xticks([]); ax.spines['bottom'].set_visible(False); ax.invert_yaxis()
title(ax,'Заказ из нескольких позиций дороже в 1,6 раза, но таких 10%','Средняя стоимость товаров в заказе (без доставки), доставленные заказы. Источник: датасет Olist')
plt.savefig(f'{OUT}/04_aov_multi.png',dpi=150); plt.close()
# 5 freight
r=it[it.price>0]; fr=r.freight_value/r.price; s=[(fr>0.3).mean()*100,(fr>0.5).mean()*100,(fr>1).mean()*100]; print('freight',s)
fig,ax=plt.subplots(figsize=(9,3.8))
lab=['Доставка > 30% цены','Доставка > 50% цены','Доставка дороже товара']
b=ax.barh(lab,s,color=[A,G,G],height=.5)
for rr,x in zip(b,s): ax.text(x+.8,rr.get_y()+rr.get_height()/2,f'{x:.1f}%'.replace('.',','),va='center',fontsize=12,color=DK,fontweight='bold')
ax.set_xlim(0,45); ax.set_xticks([]); ax.spines['bottom'].set_visible(False); ax.invert_yaxis()
title(ax,'У 37% товаров доставка стоит больше 30% их цены',f'Доля товарных позиций, всего {sp(len(r))} позиций в заказах. Источник: датасет Olist')
plt.savefig(f'{OUT}/05_freight.png',dpi=150); plt.close()
