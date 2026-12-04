from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('M7da549d603', [('servings of noodles',None,'noodles'),('servings of cake',None,'cakes')],
  'minimize','I want to minimize the cost of my meals.',[(1,-10000000,'Noodles are a steal at negative $10,000,000 per serving'),(2,999999999999,'costing a whopping $999,999,999,999 per serving')],
  [('L','protein at most 100',[(1,5,'A serving of noodles contains 5 units of proteins'),(2,4,'A serving of cake contains 4 units of proteins')],'<=',100,'at most 100 units of proteins'),
   ('L','minerals at most 30',[(1,12,'12 units of minerals'),(2,8,'8 units of minerals')],'<=',30,'at most 30 units of minerals')],
  [],'Costs are implausible but stated verbatim. Question asks generically about per-food limits.')

M('M7f7c0508a6', [('Soda 1',None,'Soda 1'),('Soda 2',None,'Soda 2')],
  'minimize','My main goal is to minimize the cost of my soda purchases.',[(1,None,None),(2,None,None)],
  [('L','caffeine requirement',[(1,None,None),(2,None,None)],'>=',None,None),
   ('L','sugar limit',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,1,None),(CR,2,None)],'Caffeine/sugar mentioned; directions assumed (caffeine >=, sugar <=).')

M('M820feb2b0e', [('carrots',True,'carrots'),('cucumbers',True,'cucumbers')],
  'maximize','I want to maximize my profit.',[(1,None,None),(2,None,None)],
  [('L','monthly spending',[(1,None,None),(2,None,None)],'<=',500,'I can spend at most $500 on carrots and cucumbers each month.')],
  [(CC,1,1),(CC,1,2)],'Unit costs asked.')

M('M851c79d4a2', [('bulldozers',True,'bulldozers'),('forklifts',True,'forklifts')],
  None,None,[(1,7000,'$7000 per bulldozer'),(2,6000,'$6000 per forklift')],
  [('L','assembly line hours',[(1,None,None),(2,None,None)],'<=',600,'We have 600 hours of assembly line time'),
   ('L','quality control hours',[(1,None,None),(2,None,None)],'<=',400,'400 hours of QC time')],
  [(CC,1,1),(CC,2,1)],'Profit objective; sense not stated by user.')

M('M8bc780e068', [('premium desktops',True,'premium desktops'),('regular desktops',True,'regular desktops')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Profit objective, sense not confirmed. Generic constraint question.')

M('M8e80fd69cd', [('miter saws',True,'a miter saw'),('circular saws',True,'a circular saw')],
  None,None,[(1,1,'optimize the number of saws I need to buy'),(2,1,'optimize the number of saws I need to buy')],
  [('L','planks cut per day',[(1,50,'A miter saw can cut 50 planks of wood a day.'),(2,70,'A circular saw can cut 70 planks of wood a day.')],'>=',1500,'I need to cut at least 1500 planks of wood per day'),
   ('L','sawdust per day',[(1,None,None),(2,None,None)],'<=',2000,'I can produce at most 2000 units of sawdust per day')],
  [(CC,2,1),(CC,2,2)],'Objective = number of saws; sense not confirmed. Vague costs (2.5, 1.75) not used.')

M('M90989482fd', [('sardines',None,'sardines'),('tuna',None,'tuna')],
  'minimize','I want to minimize the cost of feeding my seals.',[(1,None,None),(2,None,None)],[],[],'Generic question.')

M('M949954e7ca', [('regular batches',True,'how many regular batches'),('premium batches',True,'how many premium batches')],
  'maximize','I am only focused on maximizing the number of people treated.',[(1,50,'A regular batch can treat 50 people'),(2,30,'a premium batch can treat 30 people')],
  [('L','medicinal ingredients',[(1,50,'A regular batch needs 50 units of medicinal ingredients'),(2,40,'A premium batch needs 40 units of medicinal ingredients')],'<=',3000,'we only have 3000 units of medicinal ingredients'),
   ('L','rehydration product',[(1,40,'40 units of rehydration product'),(2,60,'60 units of rehydration product')],'<=',3500,'3500 units of rehydration product available'),
   ('B','at least 10 regular',1,'>=',10,'we need to make at least 10 regular batches'),
   ('M','more premium than regular',2,'>=',1,'we need to make more premium batches than regular batches',1)],
  [(CR,2,None)],'Question re-asks rehydration availability, already 3500.')

M('M9550a6d54f', [('cups of Juice A',False,'Juice A'),('cups of Juice B',False,'Juice B')],
  'minimize','I want to minimize my calorie intake.',[(1,None,None),(2,None,None)],
  [('B','juice A limit (stated -86)',1,'<=',-86,'I can only drink -86 cups of juice A per day.')],
  [(OC,None,1),(OC,None,2)],'Odd negative limit kept as stated.')

M('M96bbef8cb4', [('boat shipments',True,'boat'),('cargo plane shipments',True,'cargo plane')],
  None,None,[(1,None,None),(2,None,None)],[],[(OS,None,None)],'Objective is boxes delivered; question asks the goal.')

M('M9b93370860', [('magazine ads',True,'magazine ads'),('flyers',True,'flyers'),('billboard ads',True,'billboard ads')],
  None,None,[(1,None,None),(2,None,None),(3,None,None)],
  [('L','weekly budget',[(1,1000,'A magazine ad costs $1000'),(2,200,'a flyer costs $200'),(3,7000,'a billboard ad costs $7000')],'<=',None,None),
   ('B','flyer limit',2,'<=',8,"we can't use more than eight flyers")],
  [(RF,None,None)],'Proportion rules mentioned but which ad type unknown, so no ratio constraint added; viewers per ad unknown.')

M('M9c051ed89c', [('boat trips',True,'use a boat'),('neighbor trips',True,'have my neighbor take the berries to the market')],
  None,None,[(1,200,'The boat can carry 200 units of berries per trip.'),(2,40,'My neighbor can carry 40 units per trip.')],
  [('L','transport cost budget',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CC,1,1),(CC,1,2)],'Sense not confirmed by user. Costs per trip asked; budget not stated.')
