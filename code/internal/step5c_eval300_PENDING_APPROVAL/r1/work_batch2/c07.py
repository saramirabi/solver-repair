from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('Mde966e7035', [('cereal A amount',False,'cereal A'),('cereal B amount',False,'cereal B')],
  'minimize','optimize my cereal mix to minimize costs',[(1,None,None),(2,None,None)],[],[],'Question asks about unspecified nutrient minimums; no specific element yet.')

M('Me013dedc61', [('airline investment',False,'airline'),('railway investment',False,'railway industries')],
  'maximize','I want to maximize my profit',[(1,None,None),(2,None,None)],
  [('L','total investment',[(1,1,None),(2,1,None)],'<=',50000,'I am willing to invest up to $50,000.')],
  [],'Question asks generically about per-industry requirements.')

M('Me1bed7e48e', [('meatball sandwiches',True,'meatball sandwiches'),('ham sandwiches',True,'ham sandwiches')],
  'maximize','My goal is to maximize my profit.',[(1,3,'$3 per meatball sandwich'),(2,3.5,'$3.50 for each ham sandwich')],
  [('L','meat',[(1,25,'Each meatball sandwich uses 25 grams of meat'),(2,30,'Each ham sandwich needs 30 grams of meat')],'<=',4000,'I have 4000 grams of meat available.'),
   ('L','cheese',[(1,10,'10 grams of cheese'),(2,25,'25 grams of cheese')],'<=',5000,'I have 5000 grams of cheese available.'),
   ('L','sauce',[(1,50,'50 grams of sauce'),(2,20,'20 grams of sauce')],'<=',5200,'5200 grams of sauce')],
  [(CR,3,None)],'Question re-asks sauce availability, already 5200.')

M('Me43c17cc5f', [('premium consoles',True,'the premium'),('regular consoles',True,'the regular')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','testing time',[(1,None,None),(2,None,None)],'<=',None,None),
   ('L','IC chips',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,1,None)],'Profit objective; sense not confirmed.')

M('Me48eedae05', [('pairs of skis',True,'how many pairs of skis'),('snowboards',True,'how many snowboards')],
  None,None,[(1,200,'I make a profit of $200 on each one'),(2,175,'I make a profit of $175 on each')],
  [('L','budget',[(1,500,'Each pair of skis costs me $500'),(2,400,'Each snowboard costs $400')],'<=',20000,'I have a limited budget of $20,000.'),
   ('B','min skis',1,'>=',10,'I expect to sell at least 10'),('B','max skis',1,'<=',30,'no more than 30 pairs of skis'),
   ('M','snowboards <= 0.5 x skis',2,'<=',0.5,"I can't sell more than half as many snowboards as skis",1)],
  [],'Profit objective; sense not confirmed. Question asks to restate known restrictions.')

M('Me6816dce0c', [('desk-lamps',True,'desk-lamps'),('night-lamps',True,'night-lamps')],
  None,None,[(1,None,None),(2,None,None)],
  [('B','daily desk-lamp limit',1,'<=',None,None),('B','daily night-lamp limit',2,'<=',None,None)],
  [(CR,1,None),(CR,2,None)],'Profit objective; sense not confirmed. Daily limits asked.')

M('Mebc5457c07', [('taxi ads',True,'taxis'),('bus ads',True,'buses'),('private car ads',True,'privately owned cars')],
  'maximize','Our main goal is to maximize the number of people who see our ads.',[(1,None,None),(2,None,None),(3,None,None)],
  [('L','budget',[(1,1000000000000,'A taxi ad costs around $1,000,000,000,000'),(2,999999999999999,'a bus ad costs $999,999,999,999,999'),(3,1,'a car ad costs $1!')],'<=',20000,'Our budget for this campaign is $20,000.'),
   ('B','bus ads max 8',2,'<=',8,'maximum of 8 ads from a single company'),
   ('R','taxi at most 30%',1,'<=',0.3,'no more than 30% of our ads are on taxis'),
   ('R','cars at least 20%',3,'>=',0.2,'at least 20% are on privately owned cars')],
  [(CC,1,1),(CC,1,2),(CC,1,3)],'Ad costs stated implausibly; kept verbatim, agent re-asks. Viewers per ad unknown.')

M('Med55fb168a', [('beam bridges',True,'beam bridges'),('truss bridges',True,'truss bridges')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','popsicle sticks',[(1,None,None),(2,None,None)],'<=',600,'We have 600 popsicle sticks'),
   ('L','glue',[(1,None,None),(2,None,None)],'<=',None,None),
   ('B','at most 5 truss',2,'<=',5,'We can build at most 5 truss bridges'),
   ('M','more beam than truss',1,'>=',1,'we need to build more beam bridges than truss bridges',2)],
  [(OC,None,1),(OC,None,2)],'Glue limit contradictory (100 units, 50%, 150 units), left null. Sense not confirmed.')

M('Med809bbf0b', [('solar investment',False,'solar energy industry'),('wind investment',False,'wind energy industry')],
  'maximize',"I'm aiming to make a profit so large",[(1,None,None),(2,None,None)],
  [('L','total budget',[(1,1,None),(2,1,None)],'<=',50000,'I have $50,000 available to invest.')],
  [(OC,None,1),(OC,None,2)],'Sense inferred from user aiming for large profit.')

M('Mf039337d64', [('trucks',True,'trucks'),('ships',True,'ships'),('vans',True,'vans')],
  None,None,[(1,None,None),(2,None,None),(3,None,None)],
  [('L','transport budget',[(1,None,None),(2,None,None),(3,None,None)],'<=',250,'I can only spend a maximum of $250 on transportation.'),
   ('M','fewer trucks than vans',1,'<=',1,'I need to have fewer trucks than vans',3)],
  [(CC,1,1),(CC,1,2),(CC,1,3)],'Ships added in a later correction. Sense not confirmed; capacities unknown.')

M('Mf714a755c1', [('backpacks',True,'backpacks'),('handbags',True,'handbags')],
  'minimize','My goal is to minimize my production costs.',[(1,5,'It costs $5 to produce a backpack'),(2,8,'$8 to produce a handbag')],
  [('L','machine running time',[(1,None,None),(2,None,None)],'>=',3000,'the machine needs to run for at least 3000 minutes each week'),
   ('L','total items',[(1,1,None),(2,1,None)],'>=',180,'we need to produce at least 180 items total')],
  [(CC,1,1),(CC,1,2)],'Machine minutes per item asked.')

M('Mf7ec028d28', [('acres of almonds',False,'almonds'),('acres of pecans',False,'pecans')],
  'maximize','I want to maximize my net revenue.',[(1,None,None),(2,None,None)],
  [('L','land',[(1,1,None),(2,1,None)],'<=',80,'I have 80 acres of land.'),
   ('L','labor',[(1,None,None),(2,None,None)],'<=',None,None),
   ('L','maintenance budget',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,2,None)],'Nonsensical percentages ignored. Labor availability asked.')

M('Mf8a46cf499', [('gel nail paint units',True,'gel'),('acrylic nail paint units',True,'acrylic')],
  'maximize','I want to maximize my total monthly profit.',[(1,None,None),(2,None,None)],[],[(OC,None,1),(OC,None,2)],'Profit per unit asked.')

M('Mfb3666edd3', [('large boxes',True,'how many large boxes'),('small boxes',True,'how many small boxes')],
  'maximize','My goal is to maximize the total number of individual chocolates transported',[(1,None,None),(2,None,None)],[],[],'Chocolates per box unknown. Generic constraint question.')
