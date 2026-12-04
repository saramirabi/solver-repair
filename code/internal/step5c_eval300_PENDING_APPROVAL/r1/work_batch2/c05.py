from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('M9d5e7a0595', [('office chairs',True,'office chairs'),('dining chairs',True,'dining chairs')],
  'maximize','I want to maximize my profit!',[(1,None,None),(2,None,None)],
  [('L','purchase budget',[(1,None,None),(2,None,None)],'<=',20000,"I don't want to invest more than $20000 on chairs."),
   ('L','monthly demand',[(1,1,None),(2,1,None)],'<=',130,'a monthly demand of at most 130 total chairs')],
  [(CC,1,1),(OC,None,1),(CC,1,2),(OC,None,2)],'Exaggerated billions/100M sq ft remark superseded by $20000 budget.')

M('M9d7f7d714b', [('servings of almonds',None,'servings of almonds'),('servings of cashews',None,'cashews')],
  'minimize','I want to minimize my fat intake.',[(1,None,None),(2,None,None)],
  [('L','calories',[(1,200,'A serving of almonds contains 200 calories'),(2,300,'A serving of cashews contains 300 calories')],'>=',10000,'at least 10,000 calories'),
   ('L','protein',[(1,20,'20 grams of protein'),(2,25,'25 grams of protein')],'>=',800,'800 grams of protein this week'),
   ('M','almonds >= 2 x cashews',1,'>=',2,'at least twice as many servings of almonds as cashews',2)],
  [(OC,None,1),(OC,None,2)],'Fat per serving asked.')

M('Ma1f7c38fbe', [('chocolate chip batches',True,'chocolate chip cookies'),('oatmeal batches',True,'oatmeal cookies')],
  'maximize','We want to make as many batches of cookies as possible.',[(1,1,'as many batches of cookies as possible'),(2,1,'as many batches of cookies as possible')],
  [('L','flour',[(1,None,None),(2,None,None)],'<=',3000,'We have 3000g of flour'),
   ('L','butter',[(1,None,None),(2,None,None)],'<=',2000,'2000g of butter')],
  [(CC,1,1),(CC,2,1),(CC,1,2),(CC,2,2)],'Per-batch flour and butter asked.')

M('Ma23abfba5e', [('cutting boards',True,'cutting boards'),('knife handles',True,'knife handles')],
  None,None,[(1,None,None),(2,None,None)],
  [('B','max cutting boards',1,'<=',30,'maximum of 30 cutting boards'),('B','max knife handles',2,'<=',50,'50 knife handles each week')],
  [(OC,None,1),(OC,None,2)],'Profit objective; sense not confirmed. Production times not given.')

M('Ma486a20d14', [('burritos',True,'burritos'),('sandwiches',True,'sandwiches')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Profit objective, sense not confirmed. Generic constraint question.')

M('Maa4def0cf6', [('hammer packages',True,'packages of hammers'),('screwdriver packages',True,'screwdrivers')],
  None,None,[(1,140,'I make a profit of 140 litre from each package of hammers'),(2,135,'$135 from each package of screwdrivers')],
  [('L','lathe minutes',[(1,28,'A package of hammers takes 28 minutes on the lathe'),(2,23,'A package of screwdrivers takes 23 minutes on the lathe')],'<=',720,'both have a maximum of 720 minutes available each day'),
   ('L','CNG machine minutes',[(1,82,'82 minutes on the CNG machine'),(2,76,'76 minutes on the CNG machine')],'<=',720,'both have a maximum of 720 minutes available each day')],
  [(OC,None,1),(OC,None,2)],'Hammer profit stated as "140 litre" (odd unit); clarification asked. Sense not confirmed.')

M('Mac1a13c661', [('healthcare investment',False,'healthcare'),('fashion investment',False,'fashion industries')],
  'maximize','I want to maximize my profit.',[(1,None,None),(2,None,None)],[],[],'Generic question about investment limits.')

M('Mac571cde18', [('limousines',True,'limousines'),('buses',True,'buses')],
  'minimize','My main goal is to minimize the total number of vehicles I use.',[(1,1,'minimize the total number of vehicles'),(2,1,'minimize the total number of vehicles')],
  [('L','guests transported',[(1,None,None),(2,None,None)],'>=',None,None)],
  [(CC,1,1),(CC,1,2)],'"Guests only prefer a bus" unclear, not modelled. Capacities asked.')

M('Mb0ee5d419f', [('LED display investment',False,'LED display industry'),('microprocessor investment',False,'microprocessor industry')],
  'maximize',"I'm trying to maximize my total return on investment.",[(1,0.04,'yields a return of 4%'),(2,0.055,'The return on investment in the microprocessor industry is 5.5%.')],
  [('R','at least 20% LED',1,'>=',0.2,'invest at least 20% of the money in the LED display industry'),
   ('R','at most 65% microprocessor',2,'<=',0.65,'not supposed to invest more than 65% in the microprocessor industry'),
   ('L','total budget',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,3,None)],'Budget asked; added as total constraint.')

M('Mb1754044fd', [('bike trips',True,'how many delivery trips to schedule by bike'),('car trips',True,'how many by car')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Objective total delivery time; sense not confirmed. Generic constraint question.')

M('Mb9b49963e9', [('hours of method A',False,'method A'),('hours of method B',False,'method B')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','special element',[(1,60,'Method A uses 60 units of the special element per hour'),(2,65,'method B uses 65 units per hour')],'<=',None,None),
   ('L','fabric requirement',[(1,None,None),(2,None,None)],'>=',None,None),
   ('L','plastic requirement',[(1,None,None),(2,None,None)],'>=',None,None)],
  [(CR,2,None),(CR,3,None)],'Objective total time; sense not stated. Production rates unknown.')

M('Mbd86592ef4', [], None,None,[],[],[(OS,None,None)],'Only goal of shipping products mentioned; no variables yet.')
