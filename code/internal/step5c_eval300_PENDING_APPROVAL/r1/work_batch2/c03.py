from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('M6084b3a8df', [('retail stores',True,'retail stores'),('factory outlets',True,'factory outlets')],
  'minimize','to minimize the total number of stores',[(1,1,'minimize the total number of stores'),(2,1,'minimize the total number of stores')],
  [('R','at least 50% via retail',1,'>=',0.5,'we have to sell at least 50% of our clothes in retail stores'),
   ('L','customers per day',[(1,200,'A retail store brings in 200 customers every day.'),(2,80,'A factory outlet brings in 80 customers every day.')],'>=',None,None),
   ('L','employees',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CC,3,1),(CC,3,2)],'50% stated as share of clothes ("about one-fourth" contradicts); customer/employee limits not given.')

M('M63480d8665', [('cheap paint liters',False,'a cheap paint'),('expensive paint liters',False,'an expensive type')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','quality requirement',[(1,50,'The cheap paint has a quality rating of 50'),(2,90,'the expensive paint is rated at 90')],'>=',None,None)],
  [(OC,None,1),(OC,None,2)],'Cost objective; user said optimize, sense not explicit. Required quality level not stated.')

M('M6403f8aca1', [('avocado investment',False,'avocado industry'),('kale investment',False,'kale industry')],
  'maximize','My primary goal is to maximize my return on investment.',[(1,None,None),(2,None,None)],
  [('L','total budget',[(1,1,None),(2,1,None)],'<=',300000,'I have $300,000 to invest.'),
   ('R','at least 30% avocado',1,'>=',0.3,'invest at least 30% in the avocado industry'),
   ('R','at most 60% kale',2,'<=',0.6,'at most 60% in the kale industry')],
  [(OC,None,1),(OC,None,2)],'User later oddly said they do not want to optimize; earlier maximize kept.')

M('M6676d60ea6', [('digital watches',True,'digital'),('analog watches',True,'analog watches')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Profit objective, sense not explicit. Generic constraint question.')

M('M72a6703df8', [], None,None,[],[],[],'Empty dialogue; nothing modelled yet.')

M('M72bf5adc57', [('general purpose vessel sets',True,'general purpose vessels'),('pharmaceutical vessel sets',True,'pharmaceutical vessels'),('pressure vessel sets',True,'pressure vessels')],
  None,None,[(1,None,None),(2,None,None),(3,None,None)],
  [('L','iron ore',[(1,3.5,'requires 3.5 tons of iron ore'),(2,4,'requires 4 tons of iron ore'),(3,2,'requires 2 tons of iron ore')],'<=',120,'120 tons of iron ore'),
   ('L','zinc ore',[(1,2,'2 tons of zinc ore'),(2,5,'5 tons of zinc ore'),(3,3.5,'3.5 tons of zinc ore')],'<=',70,'70 tons of zinc ore each month')],
  [(OC,None,1),(OC,None,2),(OC,None,3)],'Profit objective; sense not confirmed by user.')

M('M770966b675', [('glass bottles',True,'glass bottles'),('plastic bottles',True,'plastic bottles')],
  'maximize','I want to maximize the total number of bottles we make.',[(1,1,'maximize the total number of bottles'),(2,1,'maximize the total number of bottles')],
  [('L','water availability',[(1,None,None),(2,None,None)],'<=',None,None),
   ('B','plastic bottle demand',2,'>=',None,None)],
  [(CR,2,None)],'Water usage and plastic demand mentioned without values.')

M('M7863c25c1a', [('bracelets',True,'bracelets'),('rings',True,'rings')],
  'maximize','to make the most money',[(1,None,None),(2,None,None)],
  [('B','bracelet team limit',1,'<=',4,'maximum of 4 bracelets per day'),
   ('B','ring team limit',2,'<=',7,'maximum of 7 rings per day'),
   ('L','master jeweler inspection',[(1,1,None),(2,1,None)],'<=',30,'he can only inspect a maximum of 30 pieces of jewelry per day')],
  [(OC,None,1),(OC,None,2)],'Profit per item asked.')

M('M7c1a0c004a', [('pop investment',False,'pop'),('rap investment',False,'rap'),('country investment',False,'country'),('indie investment',False,'indie')],
  'maximize','to maximize my overall return on investment',[(1,None,None),(2,None,None),(3,None,None),(4,None,None)],
  [('B','rap limit',2,'<=',30,"I can't invest more than 30 grams in the rap industry.")],
  [],'Rap limit stated in odd unit (grams). Generic question for other limits.')

M('M7c4f5fc7ec', [('acres of daisies',False,'how many acres to dedicate to daisies'),('acres of peonies',False,'how many acres to dedicate to peonies')],
  'maximize','to make the most profit',[(1,None,None),(2,None,None)],
  [('L','seed budget',[(1,None,None),(2,None,None)],'<=',None,None),
   ('L','land available',[(1,1,None),(2,1,None)],'<=',None,None)],
  [],'Budget and land mentioned without values. Generic question.')

M('M7ce8363964', [('Clear Liquid detergent',None,'Clear Liquid'),('Fresh Mint detergent',None,'Fresh Mint')],
  'minimize','minimize cost while meeting the chemical requirements',[(1,None,None),(2,None,None)],
  [('L','soap requirement',[(1,None,None),(2,None,None)],'>=',None,None),
   ('L','citric acid requirement',[(1,None,None),(2,None,None)],'>=',None,None)],
  [(CC,1,1),(CC,1,2),(CC,2,1),(CC,2,2),(OC,None,1),(OC,None,2)],'Direction of soap/citric acid constraints assumed as requirements (>=).')

M('M7cebd5e1fc', [('regular desks',True,'regular desks'),('standing desks',True,'standing desks')],
  'maximize','to maximize profit',[(1,None,None),(2,None,None)],
  [('L','wood',[(1,20,'A regular desk needs 20 units of wood'),(2,15,'a standing desk needs 15 units')],'<=',4000,'We have 4000 units of wood available'),
   ('L','packaging time',[(1,10,'Regular desks take 10 minutes to package'),(2,20,'standing desks take 20 minutes')],'<=',1500,'1500 minutes of packaging time')],
  [(OC,None,1),(OC,None,2)],'Half-desk mention ignored.')
