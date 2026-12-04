from lib import *
CASES=[]
def add(*a): CASES.append(build(*a))
NN=(None,None)

add('M9fdc1ee3df',
 [v('shampoo bottles',True,'Each shampoo bottle makes a profit of $5'),v('conditioner bottles',True,'each conditioner bottle makes a profit of $6.')],
 O('maximize','optimize the number of bottles we fill to maximize our profit.',[(5,'Each shampoo bottle makes a profit of $5'),(6,'each conditioner bottle makes a profit of $6.')]),
 [bnd('minimum shampoo bottles',1,'>=',10000,'We have to fill at least 10,000 shampoo bottles and 1 million conditioner bottles every day'),
  bnd('minimum conditioner bottles',2,'>=',1000000,'We have to fill at least 10,000 shampoo bottles and 1 million conditioner bottles every day'),
  lin('filling minutes',[(3,'Each shampoo bottle takes 3 minutes to fill'),(4,'each conditioner bottle takes 4 minutes to fill.')],'<=',300,'We only have 300 minutes available each day for filling bottles.')],
 [rhs(1),rhs(2)],'Minimums (10,000 and 1 million) stated in an exaggerated reply; kept verbatim, agent re-asks them.')

add('Ma022910f69',
 [v('tennis rackets',True,'how many tennis rackets and how many badminton rackets to make.'),v('badminton rackets',True,'how many tennis rackets and how many badminton rackets to make.')],
 O('maximize','I want to maximize the total profit from selling tennis and badminton rackets.'),
 [lin('molding minutes',[NN,NN],'<=',3000,'We have 3000 minutes available for molding and 3500 minutes available for stringing.'),
  lin('stringing minutes',[NN,NN],'<=',3500,'We have 3000 minutes available for molding and 3500 minutes available for stringing.')],
 [oc(1),oc(2)],'Negative limits (-100,000/-250,000) superseded by 3000/3500. Times per racket unknown.')

add('Ma60549333e',
 [v('cakes',True,'We make cakes and pies.'),v('pies',True,'We make cakes and pies.')],
 O(None,None),
 [lin('sugar',[(4,'Each cake needs 4 units of sugar and 5 units of flour.'),(5,'Each pie needs 5 units of sugar and 3 units of flour.')],'<='),
  lin('flour',[(5,'Each cake needs 4 units of sugar and 5 units of flour.'),(3,'Each pie needs 5 units of sugar and 3 units of flour.')],'<=')],
 [rhs(1),rhs(2)],'Only "optimize my revenue". Revenue per item and resource availability unknown.')

add('Ma95b3f3601',
 [v('batches of bagels',True,'We measure production in batches.'),v('batches of croissants',True,'We measure production in batches.')],
 O(None,None),
 [lin('dough mixer hours',[(2,'A batch of bagels takes 2 hours in the dough mixer and 3.5 hours in the oven.'),(1.5,'Croissants take 1.5 hours in the mixer and 2 hours in the oven.')],'<=',2500,'Each machine can run for at most 2500 hours per year.'),
  lin('oven hours',[(3.5,'A batch of bagels takes 2 hours in the dough mixer and 3.5 hours in the oven.'),(2,'Croissants take 1.5 hours in the mixer and 2 hours in the oven.')],'<=',2500,'Each machine can run for at most 2500 hours per year.')],
 [oc(1),oc(2)],'Incoherent 40%/60%/70% ratio statement not modelled. Only "optimize total profit".')

add('Mac0f37c1ec',
 [v('bus trips',True,'I can decide how many trips to make by bus and how many trips to make by car.'),v('car trips',True,'I can decide how many trips to make by bus and how many trips to make by car.')],
 O(None,None),
 [bnd('bus trip limit',1,'<='),bnd('car trip limit',2,'<=')],
 [rhs(1),rhs(2)],'User said "optimize" transport time; minimize not confirmed. Trip limits asked.')

add('Mb56e4c95b3',
 [v('golf carts',True,'We have golf carts and pull carts.'),v('pull carts',True,'We have golf carts and pull carts.')],
 O('minimize','I want to minimize the total number of carts needed.',[(1,'I want to minimize the total number of carts needed.')]*2),
 [lin('guests transported',[NN,NN],'>=')],
 [cc(1,1),cc(1,2)],'Guests capacity per cart asked; guest total unknown.')

add('Mb702584825',
 [v('wide trails',True,'We have two trail types: wide trails and narrow trails.'),v('narrow trails',True,'We have two trail types: wide trails and narrow trails.')],
 O('minimize','optimize the number of trails to minimize the garbage produced.'),
 [lin('visitors accommodated',[(50,'A wide trail can accommodate 50 visitors daily'),(20,'a narrow trail can hold 20 visitors.')],'>=')],
 [SENSE],'Garbage per trail and visitor requirement unknown. Agent asks goal already stated as minimize garbage.')

add('Mb7847a0d02',
 [v('bike shifts',True,'A bike shift usually allows me to deliver 10 orders'),v('scooter shifts',True,'a scooter shift usually nets me 7 deliveries.')],
 O(None,None,[(50,'Bike shifts usually bring in $50 in tips'),(43,'scooter shifts bring in $43.')]),
 [tot('total shifts','<=',40,'I can only work 40 shifts a month'),
  lin('energy',[(5,'A bike shift uses up 5 units of energy'),(6,'a scooter shift uses up 6 units of energy.')],'<=',230,'I have a limited amount of energy, which is 230 units.'),
  lin('orders delivered',[(10,'A bike shift usually allows me to deliver 10 orders'),(7,'a scooter shift usually nets me 7 deliveries.')],'>=',320,'I deliver at least 320 orders each month.'),
  bnd('minimum scooter shifts',2,'>=',5,'I need to have at least 5 shifts on a scooter.')],
 [SENSE],'User only said "optimize the amount of tips"; sense asked.')

add('Mbb56da7c09',
 [v('chewable pills',True,'optimize the number of chewable and regular pills I take'),v('regular pills',True,'optimize the number of chewable and regular pills I take')],
 O('minimize','to meet my vitamin requirements at the lowest cost.'),
 [lin('vitamin requirements',[NN,NN],'>=')],
 [SENSE],'Lowest cost stated in opening; vitamin requirements mentioned without values. Agent asks goal.')

add('Mbf600baf43',
 [v('crepe cakes',True,'I make crepe cakes, sponge cakes, and birthday cakes.'),v('sponge cakes',True,'I make crepe cakes, sponge cakes, and birthday cakes.'),v('birthday cakes',True,'I make crepe cakes, sponge cakes, and birthday cakes.')],
 O('maximize','birthday cakes I make to maximize my profit.'),
 [lin('batter grams',[(400,'A crepe cake needs 400 grams of batter and 200 grams of milk.'),(500,'A sponge cake requires 500 grams of batter and 300 grams of milk.'),(450,'A birthday cake requires 450 grams of batter and 350 grams of milk.')],'<=',20000,'I have 20000 grams of batter and 14000 grams of milk.'),
  lin('milk grams',[(200,'A crepe cake needs 400 grams of batter and 200 grams of milk.'),(300,'A sponge cake requires 500 grams of batter and 300 grams of milk.'),(350,'A birthday cake requires 450 grams of batter and 350 grams of milk.')],'<=',14000,'I have 20000 grams of batter and 14000 grams of milk.')],
 [oc(1),oc(2),oc(3)],'Profit per cake asked.')

add('Mbf6f26e09b',
 [v('kg Low Quality paint',False,'We produce three types of paint: Low Quality, Regular Quality, and Premium Quality.'),v('kg Regular Quality paint',False,'We produce three types of paint: Low Quality, Regular Quality, and Premium Quality.'),v('kg Premium Quality paint',False,'We produce three types of paint: Low Quality, Regular Quality, and Premium Quality.')],
 O(None,None,[(100,'We make a profit of $100 per kg of Low Quality paint sold.'),(200,'The profit per kg for selling Regular Quality paint is $200'),(230,'for Premium Quality paint is $230.')]),
 [lin('dye kg',[(6,'you need 6 kg of dye and 20 kg of filler.'),(10,'you need 10 kg of dye and 10 kg of filler.'),(15,'you need 15 kg of dye and 2 kg of filler.')],'<=',300,'each week we produce 300 kg of dye and 200 kg of filler.'),
  lin('filler kg',[(20,'you need 6 kg of dye and 20 kg of filler.'),(10,'you need 10 kg of dye and 10 kg of filler.'),(2,'you need 15 kg of dye and 2 kg of filler.')],'<=',200,'each week we produce 300 kg of dye and 200 kg of filler.')],
 [SENSE],'All coefficients known; user said only "optimize my profit", sense asked.')

add('Mc0c62a1efd',
 [v('units of Kommand',True,"I'm considering stocking Kommand and Kontrol."),v('units of Kontrol',True,"I'm considering stocking Kommand and Kontrol.")],
 O('minimize','My goal is to minimize the cost of the campaign.',[(14,'It costs $14 for each unit of Kommand and $8 for each unit of Kontrol.'),(8,'It costs $14 for each unit of Kommand and $8 for each unit of Kontrol.')]),
 [lin('daily budget',[(14,'It costs $14 for each unit of Kommand and $8 for each unit of Kontrol.'),(8,'It costs $14 for each unit of Kommand and $8 for each unit of Kontrol.')],'<=',500,'I have a maximum daily budget of $500 for this campaign.'),
  lin('customers attracted daily',[NN,NN],'>=',200,'I want to attract at least 200 customers into the store daily.')],
 [cc(2,1),cc(2,2)],'Budget uses unit costs. Customers attracted per game asked.')

add('Mc371d9dbea',
 [v('mango bubble teas',True,'We sell mango and lychee bubble tea.'),v('lychee bubble teas',True,'We sell mango and lychee bubble tea.')],
 O(None,None,[(8,'Each mango bubble tea needs 8 units of tea'),(6,'each lychee bubble tea needs 6 units of tea.')]),
 [lin('mango juice available',[NN,NN],'<='),lin('lychee juice available',[NN,NN],'<=')],
 [rhs(1),rhs(2)],'Objective is tea used ("optimize"), direction not confirmed. Juice limits mentioned without values.')

add('Mc3cbbdab5d',
 [v('steak meals',True,'We offer two types of meals: steak and vegetarian.'),v('vegetarian meals',True,'We offer two types of meals: steak and vegetarian.')],
 O('minimize','to minimize the total number of meals.',[(1,'to minimize the total number of meals.')]*2),
 [lin('daily profit',[NN,NN],'>=',500,'We need to make at least $500 profit every day.'),gen('<=')],
 [rhs(2),cc(2,1),cc(2,2)],'Profit per meal unknown. Further limitations asked (generic).')

add('Mc3d5c076c5',
 [v('minivans',True,'We manufacture two types of vehicles: minivans and SUVs.'),v('SUVs',True,'We manufacture two types of vehicles: minivans and SUVs.')],
 O(None,None,[(5500,'Each minivan brings in a profit of $5500'),(4000,'each SUV brings in $4000.')]),
 [gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize profit". Resources asked (generic).')

add('Mc687b3445b',
 [v('Special Formula capsules',True,'I can buy two different types of capsules: Special Formula and One Daily.'),v('One Daily capsules',True,'I can buy two different types of capsules: Special Formula and One Daily.')],
 O('minimize','optimize my vitamin intake to minimize the cost.'),
 [lin('vitamin A',[(4,'Each Special Formula capsule has 4 units of vitamin A and 5 units of vitamin B.'),(3,'One Daily capsules have 3 units of vitamin A and 7 units of vitamin B.')],'>=',25,'I need to get at least 25 units of vitamin A and 40 units of vitamin B everyday.'),
  lin('vitamin B',[(5,'Each Special Formula capsule has 4 units of vitamin A and 5 units of vitamin B.'),(7,'One Daily capsules have 3 units of vitamin A and 7 units of vitamin B.')],'>=',40,'I need to get at least 25 units of vitamin A and 40 units of vitamin B everyday.')],
 [oc(1),oc(2)],'Capsule costs asked.')

add('Mc76a9e340b',
 [v('Capsule A',True,'I have two types of capsules: Capsule A and Capsule B.'),v('Capsule B',True,'I have two types of capsules: Capsule A and Capsule B.')],
 O(None,None,[(2,'Capsule A costs $2 per capsule and Capsule B costs $3 per capsule.'),(3,'Capsule A costs $2 per capsule and Capsule B costs $3 per capsule.')]),
 [lin('targeted medicine',[(2,'Capsule A contains 2 units of targeted medicine, 3 units of pain reliever, and 1 unit of filler.'),(3,'Capsule B contains 3 units of targeted medicine, 1 unit of pain reliever, and 3 units of filler.')],'>=',20,'at least 20 units of targeted medicine, 20 units of pain reliever, and 15 units of filler.'),
  lin('pain reliever',[(3,'Capsule A contains 2 units of targeted medicine, 3 units of pain reliever, and 1 unit of filler.'),(1,'Capsule B contains 3 units of targeted medicine, 1 unit of pain reliever, and 3 units of filler.')],'>=',20,'at least 20 units of targeted medicine, 20 units of pain reliever, and 15 units of filler.'),
  lin('filler',[(1,'Capsule A contains 2 units of targeted medicine, 3 units of pain reliever, and 1 unit of filler.'),(3,'Capsule B contains 3 units of targeted medicine, 1 unit of pain reliever, and 3 units of filler.')],'>=',15,'at least 20 units of targeted medicine, 20 units of pain reliever, and 15 units of filler.')],
 [SENSE],'User said "optimize the cost"; minimize not confirmed by user. Sense asked.')

add('Md1e56d946d',
 [v('desk lamps',True,'We make desk lamps and chandeliers.'),v('chandeliers',True,'We make desk lamps and chandeliers.')],
 O(None,None,[(200,'We make a profit of $200 per desk lamp.'),(1000000000000000,'We make a profit of $1,000,000,000,000,000 per chandelier!')]),
 [lin('manufacturing minutes',[(20,'Each desk lamp takes 20 minutes of manufacturing time.'),(60,'Each chandelier takes 60 minutes of manufacturing time.')],'<=',1500,'we have 1500 minutes of manufacturing time available.'),
  lin('light bulbs',[(1,'Each desk lamp needs 1 light bulb.'),(15,'Each chandelier needs 15 light bulbs.')],'<='),
  bnd('minimum desk lamps',1,'>=',40,'we must make at least 40 desk lamps.')],
 [rhs(2)],'Chandelier profit absurd but stated verbatim. Bulb availability asked.')

add('Md408d8fc8c',
 [v('small production lines',True,'We have two types:  small production lines and large production lines.'),v('large production lines',True,'We have two types:  small production lines and large production lines.')],
 O('minimize','while minimizing the total number of production lines.',[(1,'while minimizing the total number of production lines.')]*2),
 [lin('daily demand',[NN,NN],'>=')],
 [rhs(1),cc(1,1),cc(1,2)],'Daily demand mentioned without values; -2 million to 10 billion range ignored.')

add('Md6bfea6dec',
 [v('blue pills',True,'a blue pill and a red pill.'),v('red pills',True,'a blue pill and a red pill.')],
 O('minimize','We want to minimize the cost of the pills for the patient.'),
 [lin('blood pressure medication',[(10,'The blue pill contains 10 units of blood pressure medication and 3 units of diabetes medication.'),NN],'>=',100,'the patient needs at least 100 units of blood pressure medication and 70 units of diabetes medication per week.'),
  lin('diabetes medication',[(3,'The blue pill contains 10 units of blood pressure medication and 3 units of diabetes medication.'),NN],'>=',70,'the patient needs at least 100 units of blood pressure medication and 70 units of diabetes medication per week.')],
 [cc(1,2),cc(2,2)],'Red pill content and pill costs unknown; open question most likely gets red pill content.')

add('Md9ac527f35',
 [v('boat trips',True,'how many trips to make by boat and canoe.'),v('canoe trips',True,'how many trips to make by boat and canoe.')],
 O('minimize','My main goal is to minimize the total time it takes to transport all the ducks.'),
 [bnd('max boat trips',1,'<=',12,'We know there can be at most 12 boat trips.'),
  ratio('canoe share of trips',2,'>=',0.6,'at least 60% of all the trips are by canoe.'),
  lin('ducks transported',[NN,NN],'>=',300,'We also need to transport at least 300 ducks.')],
 [cc(3,1),cc(3,2),oc(1),oc(2)],'Ducks per trip and time per trip asked.')

add('Mdcd174e81c',
 [v('model trains',True,'selling model trains and planes.'),v('model planes',True,'I make a profit of $9 per model plane.')],
 O(None,None,[(1000000,'Each model train makes me at least a million dollars!'),(9,'I make a profit of $9 per model plane.')]),
 [gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Train profit stated as "at least a million" (exaggeration, kept). Only "optimize the profit". Generic limit for open question.')

add('Mdf989b7ee0',
 [v('designers',True,'We have two types of employees: designers and assemblers.'),v('assemblers',True,'We have two types of employees: designers and assemblers.')],
 O('minimize',"We are trying to keep it as small as possible.",[(1500,'Designers earn $1,500 per week'),(1000,'assemblers earn $1,000 per week.')]),
 [gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Incoherent 10%/40% revenue remark not modelled. Hiring rules asked (generic).')

add('Me1ac3c08db',
 [v('fruit gummy bears',True,'We make two types of gummy bears: fruit gummy bears and sour gummy bears.'),v('sour gummy bears',True,'We make two types of gummy bears: fruit gummy bears and sour gummy bears.')],
 O(None,None),[gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Nonsense packaging remark ignored. Only "optimize my profit".')

add('Me22cc8bb0a',
 [v('full-time tutors',True,'full-time tutors and assistant tutors from the high school.'),v('assistant tutors',True,'full-time tutors and assistant tutors from the high school.')],
 O('minimize','The main thing I want to minimize is the total number of staff we hire',[(1,'The main thing I want to minimize is the total number of staff we hire')]*2),
 [gen('>=')],[rhs(1),cc(1,1),cc(1,2)],'Hiring requirements asked (generic).')

add('Me4230b2d2c',
 [v('regular phone models',True,'We make two phone models: a regular model and a premium model.'),v('premium phone models',True,'We make two phone models: a regular model and a premium model.')],
 O('maximize','My main goal is to maximize the profit we make from selling our phones.',[(200,'We make a profit of $200 per regular model'),(500,'$500 per premium model.')]),
 [lin('assembly minutes',[(70,'Each regular model takes 70 minutes to assemble and 25 minutes for software verification.'),(100,'Each premium model takes 100 minutes to assemble and 30 minutes for software verification.')],'<=',6000,'We have a maximum of 6000 minutes available for assembly and 4000 minutes for software verification.'),
  lin('verification minutes',[(25,'Each regular model takes 70 minutes to assemble and 25 minutes for software verification.'),(30,'Each premium model takes 100 minutes to assemble and 30 minutes for software verification.')],'<=',4000,'We have a maximum of 6000 minutes available for assembly and 4000 minutes for software verification.')],
 [oc(2)],'Model complete; agent re-asks premium profit.')

add('Me42d625673',
 [v('truck trips',True,'how many truck trips and how many car trips to make.'),v('car trips',True,'how many truck trips and how many car trips to make.')],
 O('minimize','to minimize the total gas consumption'),
 [bnd('max truck trips',1,'<=',5,'we can make at most 5 truck trips.'),
  ratio('car share of trips',2,'>=',0.3,'We also need to make at least 30% of all trips by car.'),
  lin('packages delivered',[(50,'A truck can carry 50 packages per trip'),(30,'a car can carry 30 packages per trip.')],'>=')],
 [oc(1),oc(2)],'Package requirement mentioned without value. Gas per trip asked.')

add('Me71766ebe1',
 [v('guided tour packages',True,'how many guided tour packages and how many regular tickets we should sell.'),v('regular tickets',True,'how many guided tour packages and how many regular tickets we should sell.')],
 O(None,None),
 [tot('total tickets','<=',300,'We can sell at most 300 tickets.'),
  bnd('minimum guided tours',1,'>=',50,'We have to reserve at least 50 guided tour packages.'),
  mult('regular at least twice guided',2,'>=',2,'we sell at least twice as many regular tickets as guided tour packages.',1)],
 [oc(1),oc(2)],'Only "optimize my profit"; maximize not confirmed by user.')

add('Mebf58cbfc3',
 [v('servers delivering by cart',True,'My servers can deliver by cart or by hand.'),v('servers delivering by hand',True,'My servers can deliver by cart or by hand.')],
 O('minimize','I want to minimize the total number of refills per hour.'),
 [ratio('cart share',1,'>=',0.7,'we need at least 70% of the delivery shifts to be by cart'),
  bnd('minimum hand servers',2,'>=',3,'at least 3 servers delivering by hand.'),
  lin('customer interactions per hour',[NN,NN],'>=',4000,'we want to have 4000 customer interactions per hour.')],
 [cc(3,1),cc(3,2),oc(1),oc(2)],'Interactions and refills per server asked.')

add('Mec2dce4ec7',[],O(None,None,[]),[],[SENSE],'Only business and "optimize my profit" known; no variables named yet.')

add('Mece7b58e2d',
 [v('trains',True,'I need to decide how many trains and planes to make.'),v('planes',True,'I need to decide how many trains and planes to make.')],
 O(None,None),
 [lin('woodworker minutes',[NN,NN],'<=',4000,'The woodworker only has 4000 minutes available'),
  mult('planes at least 3x trains',2,'>=',3,'we need to make at least three times as many planes as trains.',1)],
 [oc(1),oc(2)],'Time per toy unknown. Only "optimize my profit".')

add('Mee087ee1ff',
 [v('plush toys',True,'I make a profit of $4 for each plush toy'),v('action figures',True,'$4.50 for each action figure.')],
 O('maximize','I want to maximize my profit, of course!',[(4,'I make a profit of $4 for each plush toy'),(4.5,'$4.50 for each action figure.')]),
 [lin('assembly minutes',[NN,NN],'<=',1200,'I have 1200 minutes for assembly and 900 minutes for packaging.'),
  lin('packaging minutes',[NN,NN],'<=',900,'I have 1200 minutes for assembly and 900 minutes for packaging.')],
 [cc(1,1)],'Plush assembly time asked.')

add('Mf2b857e495',
 [v('t-shirts',True,'A t-shirt costs $10 to make'),v('hoodies',True,'a hoodie costs $20 to make.')],
 O(None,None,[(10,'A t-shirt costs $10 to make'),(20,'a hoodie costs $20 to make.')]),
 [tot('total items','>=',1000,'we have to make at least 1000 t-shirts or hoodies.'),
  lin('printing machine hours',[NN,NN],'>=',60,'the printing machine has to run for at least 60 hours each week.')],
 [cc(2,1),cc(2,2)],'Incoherent 50%/50%/180% remark not modelled. Only "optimize total production cost".')

add('Mf5c8699d78',
 [v('ham',None,'I need to decide how much ham and how much bacon to make.'),v('bacon',None,'I need to decide how much ham and how much bacon to make.')],
 O('maximize','I want to maximize my profits.'),
 [gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Limits asked (generic).')

add('Mf72d0f9062',
 [v('regular laptops',True,'We make regular laptops and touchscreen laptops.'),v('touchscreen laptops',True,'We make regular laptops and touchscreen laptops.')],
 O(None,None),
 [lin('manual labor time',[NN,NN],'<='),lin('calibration time',[NN,NN],'<=')],
 [rhs(1),rhs(2)],'Time limits mentioned without values. Only "optimize my profit".')

add('Mf94443ce59',
 [v('batches of hams',True,'We make hams and pork ribs.'),v('batches of pork ribs',True,'We make hams and pork ribs.')],
 O(None,None),
 [lin('meat slicer hours',[NN,NN],'<=',4000,'The meat slicer and meat packer can only run for a maximum of 4000 hours per year each.'),
  lin('meat packer hours',[NN,NN],'<=',4000,'The meat slicer and meat packer can only run for a maximum of 4000 hours per year each.')],
 [cc(1,1),cc(2,1),cc(1,2),cc(2,2)],'Only "optimize my profit". Machine hours per batch asked.')

add('Mfb811d806e',
 [v('carts',True,'We use carts and trolleys to transport the equipment.'),v('trolleys',True,'We use carts and trolleys to transport the equipment.')],
 O(None,None),[],[SENSE],'Objective about number of workers; direction not stated.')

add('Mfc81b1320d',
 [v('servings of milk',None,"I'm only focusing on milk and cheese right now."),v('servings of cheese',None,"I'm only focusing on milk and cheese right now.")],
 O('minimize','I want to minimize the cost of my dietary plan.'),
 [lin('calcium',[(10,'One serving of milk has 10 grams of calcium and 5 grams of Vitamin D.'),(8,'One serving of cheese has 8 grams of calcium and 6 grams of vitamin D.')],'>='),
  lin('vitamin D',[(5,'One serving of milk has 10 grams of calcium and 5 grams of Vitamin D.'),(6,'One serving of cheese has 8 grams of calcium and 6 grams of vitamin D.')],'>=')],
 [rhs(1),rhs(2)],'Requirements given only as 150%/200% (no absolute amounts); rhs left null. Costs unknown.')

add('Mfcf658c0f7',
 [v('maple pecan ice cream',None,'We make maple pecan and mint chocolate ice cream.'),v('mint chocolate ice cream',None,'We make maple pecan and mint chocolate ice cream.')],
 O('maximize','I want to maximize my total profit.'),
 [lin('mixing machine time',[NN,NN],'<='),lin('freezing machine time',[NN,NN],'<=')],
 [rhs(1),rhs(2)],'Machine availability asked; units of production unclear.')

add('Mfe02408c15',
 [v('regular pens',True,'how many regular pens and how many premium pens to sell each day.'),v('premium pens',True,'how many regular pens and how many premium pens to sell each day.')],
 O(None,None),[gen('<=')],[rhs(1),cc(1,1),cc(1,2)],'Only "optimize my profit". Daily sales limits asked (generic).')
