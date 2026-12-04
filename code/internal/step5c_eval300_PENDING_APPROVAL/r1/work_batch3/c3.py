from lib import *
O='objective_coefficient';CC='constraint_coefficient';R='constraint_rhs';RF='ratio_fraction';MF='multiple_factor';S='objective_sense'
N=(None,None);K='skip'
C(51).v('fishing investment',False,'fishing').v('education investment',False,'education').v('clothing investment',False,'clothing').v('pharmaceutical investment',False,'pharmaceutical industries')\
 .sense('maximize','Yes, exactly! I want to make the most of my money').oc(N,N,N,N)\
 .mult('pharma at most fishing','x4','<=',1,"I shouldn't invest more in the pharmaceutical industry than in the fishing industry",'x1')\
 .mult('education at most clothing','x2','<=',1,"the amount invested in education shouldn't exceed the amount I put into clothing",'x3')\
 .ratio('pharma at most 20%','x4','<=',0.2,'at most 20% of the total money should go to the pharmaceutical industry')\
 .lin('total budget',[(1,'I have $100,000 available to invest.')]*4,'<=',100000,'I have $100,000 available to invest.')\
 .ask((O,None,'x1'),(O,None,'x2'),(O,None,'x3'),(O,None,'x4')).note('').rec()
C(52).v('acres of carrots',False,'how many acres to plant with carrots').v('acres of beets',False,'how many acres to plant with beets').oc(N,N)\
 .lin('land',[(1,'I have 30 acres of land available.')]*2,'<=',30,'I have 30 acres of land available.')\
 .lin('other limitation (unspecified)',None,'<=').ask((R,'c2')).note('Sense not stated ("optimize my profit"). Placeholder c2 for asked requirements.').rec()
C(53).v('first-class seats',True,'first-class').v('second-class seats',True,'second-class seats').sense('maximize','Our ultimate goal is to maximize profit!').oc(N,N)\
 .lin('train capacity',[(1,'Our train carries at most 500 passengers.')]*2,'<=',500,'Our train carries at most 500 passengers.')\
 .bound('min first-class','x1','>=',100,'We reserve at least 100 seats for the first class.')\
 .mult('second-class preference vs first-class','x2','>=',None,None,'x1')\
 .ask((O,None,'x1'),(O,None,'x2')).note('Passenger preference relation mentioned without a value.').rec()
C(54).v('cream Alpha',False,'cream Alpha').v('cream Beta',False,'cream Beta').sense('minimize','We want to minimize the cost of the mixture.').oc(N,N)\
 .lin('compound X',None,'>=',4,'at least 4 units of compound X').lin('compound Y',None,'>=',8,'at least 8 units of compound Y')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(55).v('pipelines',True,'pipelines').v('trains',True,'trains').sense('minimize','I want to minimize the total number of pipelines and trains needed to transport the gas.')\
 .oc((1,'minimize the total number of pipelines and trains'),(1,'minimize the total number of pipelines and trains'))\
 .lin('gas transport requirement',None,'>=').ask((CC,'c1','x1'),(CC,'c1','x2')).note('Wormholes ignored. Capacity constraint placeholder.').rec()
C(56).v('waiters',True,'waiters').v('cooks',True,'cooks').sense('minimize','want to minimize our weekly wage bill')\
 .oc((147,'Waiters earn $147 per week'),(290,'cooks earn $290 per week'))\
 .bound('min waiters','x1','>=').bound('min cooks','x2','>=').ask((R,'c1'),(R,'c2')).note('').rec()
C(57).ask((S,)).note('Only "optimize the cost" of detergent mixture stated; no ingredients yet. Agent asks objective sense.').rec()
C(58).v('hectares of tomatoes',False,'how many hectares of tomatoes').v('hectares of potatoes',False,'how many hectares of potatoes').sense('maximize','My main goal is to maximize my profit.').oc(N,N)\
 .lin('land',[(1,'I only have 140 hectares of land available for planting')]*2,'<=',140,'I only have 140 hectares of land available for planting')\
 .bound('min tomatoes','x1','>=',20,'at least 20 hectares of tomatoes').bound('min potatoes','x2','>=',30,'30 hectares of potatoes')\
 .mult('tomatoes at most twice potatoes','x1','<=',2,'the soil can only handle growing twice as many tomatoes as potatoes','x2')\
 .ask((O,None,'x1'),(O,None,'x2')).note('').rec()
C(59).v('Package 1',True,'Package 1').v('Package 2',True,'Package 2').oc((50,'The profit per package 1 is $50'),(70,'the profit per package 2 is $70'))\
 .lin('blue fabric',[(20,'Package 1 contains 20 meters of blue fabric'),(40,'Package 2 contains 40 meters of blue fabric')],'<=',10000,'We have 10,000 meters of blue fabric')\
 .lin('red fabric',[(30,'30 meters of red fabric'),(40,'40 meters of red fabric')],'<=',12000,'12,000 meters of red fabric available')\
 .ask((S,)).note('Sense only "optimize my profits". Absurd 100-trillion minimum ignored.').rec()
C(60).v('first-class seats',True,'first-class').v('regular seats',True,'regular seats').sense('maximize','My main goal is to maximize the profit for our train company.')\
 .oc((1200,'We make a profit of $1200 on each first-class seat'),(700,'$700 on each regular seat'))\
 .lin('total seats',[(1,'we have a total of 300 seats on our train')]*2,'<=',300,'we have a total of 300 seats on our train')\
 .bound('min first-class','x1','>=',50,'We also need to keep at least 50 seats for first-class')\
 .mult('regular at least 3x first-class','x2','>=',3,'at least 3 times as many people prefer regular seats than first-class','x1')\
 .ask((R,'c1'),(R,'c2'),(MF,'c3')).note('Absurd first profit statement superseded. Question re-asks stated limits.').rec()
C(61).v('oval rocks',True,'oval').v('rectangular rocks',True,'rectangular rocks').oc(N,N)\
 .lin('production limit (unspecified)',None,'<=').ask((R,'c1')).note('Sense not stated ("optimize my profit"). Placeholder for asked limits.').rec()
C(62).v('freight train trips',True,'the number of freight train trips').v('cargo ship trips',True,'the number of cargo ship trips')\
 .oc((2000,'A freight train can carry 2000 fish per trip'),(7000,'a cargo ship can carry 7000 fish per trip'))\
 .lin('budget',[(100,'Each freight train trip costs $100'),(180,'each cargo ship trip costs $180')],'<=',1500,'we have a budget of at most $1500')\
 .mult('train trips fewer than ship trips','x1','<=',1,'the number of freight train trips must be less than the number of cargo ship trips','x2')\
 .ask((S,)).note('Sense not stated ("optimize the number of fish"); agent asks to confirm maximize. Strict < modelled as <=.').rec()
C(63).v('acres of mangoes',False,'how many acres to dedicate to mangoes').v('acres of pineapples',False,'how many acres to dedicate to pineapples')\
 .oc((400,'I make a profit of $400 per acre of mangoes'),(450,'$450 per acre of pineapples'))\
 .lin('land',[(1,'I only have 200 acres of land')]*2,'<=',200,'I only have 200 acres of land')\
 .lin('nutrient budget',None,'<=',18000,'I can only spend $18,000 on nutrients')\
 .lin('picking hours',None,'<=',350,'I only have 350 hours available for picking')\
 .ask((CC,'c2','x1'),(CC,'c2','x2')).note('Sense not stated ("optimize my profit").').rec()
