from lib import M
OC='objective_coefficient'; CC='constraint_coefficient'; CR='constraint_rhs'; RF='ratio_fraction'; MF='multiple_factor'; OS='objective_sense'

M('M0043680fdd', [('energy investment',False,'energy'),('telecom investment',False,'telecom'),('utilities investment',False,'utilities'),('health care investment',False,'health care industries')],
  None,None,[(1,0.05,'Energy: 5%'),(2,0.08,'Telecom: 8%'),(3,0.03,'Utilities: 3%'),(4,0.09,'Health care: 9%')],
  [('M','healthcare <= energy',4,'<=',1,"I can't invest more in healthcare than in energy",1),
   ('M','telecom <= utilities',2,'<=',1,"I can't invest more in telecom than in utilities",3),
   ('R','healthcare under 33% of total',4,'<=',0.33,'keep my healthcare investment under 33% of my total'),
   ('L','total budget',[(1,1,'of my total'),(2,1,'of my total'),(3,1,'of my total'),(4,1,'of my total')],'<=',None,None)],
  [(CR,4,None)],'User said "optimize" return; sense not explicitly stated by user. Budget asked, added as total constraint.')

M('M03950a9d6f', [('raincoats',True,'raincoats'),('umbrellas',True,'umbrellas')],
  None,None,[(1,7,'A raincoat costs $7'),(2,12,'an umbrella costs $12')],
  [('L','minimum weekly production (stated as -10 million)',[(1,1,None),(2,1,None)],'>=',-10000000,'we have to make at least -10 million raincoats or umbrellas every week')],
  [],'User said optimize production cost; sense not explicit. Odd negative minimum kept as stated. Generic question.')

M('M051da67672', [('temperature checks',True,'temperature checks'),('blood tests',True,'blood tests')],
  None,None,[(1,None,None),(2,None,None)],
  [('B','at least 45 blood tests',2,'>=',45,'we have to do at least 45 blood tests'),
   ('M','temperature checks >= 5 x blood tests',1,'>=',5,'at least 5 times as many temperature checks as blood tests',2),
   ('L','staff minutes',[(1,2,'A temperature check takes 2 minutes.'),(2,None,None)],'<=',22000,'we only have 22000 staff minutes available')],
  [(CC,3,2)],'Objective is number of patients; sense not confirmed by user.')

M('M05276e72e7', [('regular keyboards',True,'regular'),('mechanical keyboards',True,'mechanical keyboards')],
  None,None,[(1,None,None),(2,None,None)],
  [('B','min regular',1,'>=',165,'at least 165 regular'),('B','min mechanical',2,'>=',70,'70 mechanical keyboards each day'),
   ('B','max regular',1,'<=',300,"can't make more than 300 regular keyboards"),('B','max mechanical',2,'<=',150,'150 mechanical keyboards due to the workforce'),
   ('L','total at least 250',[(1,1,None),(2,1,None)],'>=',250,'at least 250 keyboards in total')],
  [(OC,None,1),(OC,None,2)],'Profit objective; user said optimize, sense not explicit.')

M('M0a1bbd9271', [('adhesive packages',True,'adhesives'),('plasticizer packages',True,'plasticizers')],
  'maximize','optimize daily production to maximize revenue',[(1,None,None),(2,None,None)],
  [('L','automatic device minutes',[(1,6,'the automatic device takes 6 minutes per package'),(2,8,'the automatic device takes 8 minutes per package')],'<=',450,'Each machine can only be used for 450 minutes.'),
   ('L','human-operated device minutes',[(1,5,'human-operated device takes 5 minutes per package'),(2,4,'human-operated device takes 4 minutes per package')],'<=',450,'Each machine can only be used for 450 minutes.')],
  [(OC,None,1),(OC,None,2)],'Revenue per package asked.')

M('M0a461c9970', [('senior accountants',True,'senior'),('junior accountants',True,'junior accountants')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Wage bill objective; sense not explicitly stated. Question asks generically for constraints.')

M('M0f43ccecb9', [('hybrid cars',True,'a hybrid'),('electric cars',True,'electric')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','total cars per day',[(1,1,None),(2,1,None)],'<=',10,"can't make more than 10 cars total per day"),
   ('B','hybrid sales limit',1,'<=',9,"can't sell more than 9 hybrid models"),('B','electric sales limit',2,'<=',5,'5 electric models')],
  [],'Profit objective, sense not explicit; per-car profit not given. Generic question.')

M('M14055ef04d', [('international employees',True,'international employees'),('local employees',True,'local employees')],
  None,None,[(1,500,'Our international employees earn $500 per week.'),(2,1200,'Our local employees earn $1200 per week.')],
  [],[],'Wage bill; sense not stated by user. Question asks generically for workforce requirements.')

M('M14fdf8d4ef', [('days fishing Indian Ocean',None,'how many days a week to fish in the Indian Ocean'),('days fishing Arctic Ocean',None,'how many days a week to fish in the Arctic Ocean')],
  'minimize','I want to optimize our fishing operations to minimize costs',[(1,None,None),(2,None,None)],
  [('L','fish requirement',[(1,None,None),(2,None,None)],'>=',20,'20 tons of fish'),
   ('L','crab requirement',[(1,None,None),(2,None,None)],'>=',12,'12 tons of crab'),
   ('L','shrimp requirement',[(1,None,None),(2,None,None)],'>=',10,'10 tons of shrimp every week')],
  [(OC,None,1),(OC,None,2)],'Daily catch yields per ocean not yet given.')

M('M176a775dcc', [('automatic electric jacks',True,'an automatic electric one'),('gas-powered jacks',True,'a gas-powered one')],
  None,None,[(1,None,None),(2,None,None)],[],[(OC,None,1),(OC,None,2)],'Objective is cars processed per hour; sense not stated by user.')

M('M19c3129cea', [('white cocktail amount',False,'white'),('green cocktail amount',False,'green')],
  'minimize','I want to make the Super Cocktail at the minimum cost.',[(1,None,None),(2,None,None)],[],[],'Generic question about limits/requirements.')

M('M1c680af07e', [('molar fillings',True,'molars'),('canine fillings',True,'canines')],
  'minimize','minimize the amount of painkiller needed',[(1,None,None),(2,None,None)],
  [('L','resin',[(1,None,None),(2,None,None)],'<=',3000,'I have 3000 units of resin available.'),
   ('R','at least 60% canines',2,'>=',0.6,'at least 60% of the fillings should be canines'),
   ('B','at least 45 molars',1,'>=',45,'at least 45 molars')],
  [(OC,None,1),(OC,None,2)],'Painkiller per filling asked.')

M('M1d076a6014', [('chairs',True,'chairs'),('dressers',True,'dressers')],
  None,None,[(1,None,None),(2,None,None)],[],[],'Profit objective, sense not explicit. Question asks generically about resources/limits.')

M('M239bd645cb', [('train trips',True,'train'),('truck trips',True,'truck')],
  None,None,[(1,80,'The train can carry 80 packages per trip'),(2,50,'the truck can carry 50 packages per trip')],
  [('L','transport budget',[(1,50,'It costs $50 for a train trip.'),(2,40,'It costs $40 per truck trip.')],'<=',3000,'I can only spend a maximum of $3000 on transportation.'),
   ('M','train trips <= truck trips',1,'<=',1,"the number of train trips can't be more than the number of truck trips",2)],
  [(OS,None,None)],'User said optimize packages; question asks the goal.')

M('M25417ad641', [('brownies',True,'brownies'),('lemon squares',True,'lemon squares')],
  'minimize','I want to minimize the total amount of fiber needed.',[(1,None,None),(2,None,None)],
  [('L','chocolate mix',[(1,None,None),(2,None,None)],'<=',2500,'2500 units of chocolate mix'),
   ('L','lemon mix',[(1,None,None),(2,None,None)],'<=',3300,'3300 units of lemon mix'),
   ('M','more lemon squares than brownies',2,'>=',1,'I need to make more of them than brownies',1),
   ('R','at least 40% brownies',1,'>=',0.4,'at least 40% of the items I bake are brownies')],
  [],'Mix usage and fiber per item unknown. Generic question.')

M('M26f311fefd', [('model trains',True,'model trains'),('model planes',True,'planes')],
  'maximize','I want to maximize my profits.',[(1,None,None),(2,None,None)],
  [('L','wood',[(1,3,'A model train uses 3 units of wood'),(2,4,'A model plane uses 4 units of wood')],'<=',120,'I only have 120 units of wood'),
   ('L','paint',[(1,3,'3 units of paint'),(2,2,'2 units of paint')],'<=',90,'90 units of paint available')],
  [(OC,None,1),(OC,None,2)],'Profit per item asked.')

M('M290785fdf7', [('tonometer tests',True,'tonometer'),('puff of air tests',True,'"puff of air" test')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','available time',[(1,0.05,'The tonometer test takes 0.05 hours'),(2,0.04,'The puff of air test takes 0.04 hours.')],'<=',None,None)],
  [],'Puff test time given as 0.02 then corrected to 0.04; used latest. Time limit not stated. Generic question.')

M('M2edc539a1f', [('cutting boards',True,'cutting boards'),('chairs',True,'chairs')],
  'maximize','I want to maximize my profit.',[(1,None,None),(2,None,None)],[],[],'Generic question about constraints.')

M('M333bb01739', [('bikes',True,'bikes'),('cars',True,'cars')],
  'minimize','I want to minimize the total number of bikes needed.',[(1,1,'minimize the total number of bikes needed'),(2,0,'minimize the total number of bikes needed')],
  [],[],'Objective counts bikes only. Absurd numbers quoted by user ignored as not constraints. Generic question.')

M('M33e08b71d8', [('dine-in stores',True,'a dine-in place'),('food trucks',True,'a food-truck')],
  'minimize','I want to minimize the total number of stores I open.',[(1,1,'minimize the total number of stores'),(2,1,'minimize the total number of stores')],
  [],[],'Generic question about limiting factors.')

M('M38530d8154', [('Regular Synthetic oil',None,'Regular Synthetic'),('Premium Synthetic oil',None,'Premium Synthetic')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','substance A availability',[(1,None,None),(2,None,None)],'<=',None,None),
   ('L','substance B availability',[(1,None,None),(2,None,None)],'<=',None,None),
   ('L','substance C availability',[(1,None,None),(2,None,None)],'<=',None,None)],
  [(CR,1,None),(CR,2,None),(CR,3,None)],'Profit objective, sense not explicit. Substance limits asked.')

M('M387698bf16', [('scarfs',True,'scarfs'),('toques',True,'toques')],
  None,None,[(1,None,None),(2,None,None)],
  [('L','knitting minutes',[(1,20,'It takes 20 minutes to knit a scarf'),(2,30,'30 minutes to knit a toque')],'<=',250000,'Our workers have a total of 250,000 knitting minutes available.'),
   ('B','minimum scarf demand',1,'>=',None,None),('B','minimum toque demand',2,'>=',None,None)],
  [(CR,2,None),(CR,3,None)],'Profit objective, sense not explicit. Minimum demands asked.')

M('M3badc0d50c', [('moving seat tickets',True,'moving seats'),('regular seat tickets',True,'regular seats')],
  None,None,[(1,15,'The moving seat tickets bring in more profit at $15 each.'),(2,2.5,'which is about 2.5 dollars')],
  [('L','seating capacity',[(1,1,None),(2,1,None)],'<=',None,None)],
  [(CR,1,None)],'Regular ticket profit stated oddly (25 litre ~ 2.5 dollars). Seat capacity asked.')

M('M3cd7ee5a98', [('sedans',True,'sedans'),('buses',True,'buses')],
  'minimize','I am trying to minimize the total number of vehicles needed',[(1,1,'minimize the total number of vehicles needed'),(2,1,'minimize the total number of vehicles needed')],
  [('L','pollution limit',[(1,10,'A sedan produces 10 units of pollution per day'),(2,40,'a bus produces 40 units')],'<=',800,"it can't be more than 800 units"),
   ('L','tourists served',[(1,50,'A sedan can carry 50 tourists per day.'),(2,250,'A bus can carry 250 tourists!')],'>=',4600,'at least 4600 tourists each day')],
  [(CC,2,1)],'Question re-asks sedan capacity, already given as 50.')
